"""Command-line interface for Oracle compilation and raw VLM observation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from unidomain.phygraph.compiler import load_oracle_scene
from unidomain.phygraph.pipeline import oracle_phygraph_pipeline
from unidomain.phygraph.vlm_evaluation import evaluate_closed_inventory
from unidomain.phygraph.vlm_observer import observe_image_only_candidates
from unidomain.phygraph.vlm_schemas import RawVLMCandidateScene
from unidomain.phygraph.week2_manifest import (
    Week2SceneSpec,
    load_week2_manifest,
    verify_week2_assets,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compile Oracle physical graphs or record/evaluate raw image-only "
            "VLM candidates."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("compile", "plan"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--scene", required=True, type=Path)
        subparser.add_argument("--domain", required=True, type=Path)
        subparser.add_argument("--output", required=True, type=Path)
        subparser.add_argument("--spec", type=Path)
    plan_parser = subparsers.choices["plan"]
    plan_parser.add_argument(
        "--allow-unknown",
        action="store_true",
        help=(
            "Unsafe Week-1 diagnostic: let classical PDDL collapse unknown or "
            "unmapped observations into false."
        ),
    )
    observe_parser = subparsers.add_parser(
        "observe",
        help="Run the image-only Week-2 VLM candidate baseline.",
    )
    observe_parser.add_argument("--image", required=True, type=Path)
    observe_parser.add_argument("--scene-id", required=True)
    observe_parser.add_argument("--source-task")
    observe_parser.add_argument("--output", required=True, type=Path)
    observe_parser.add_argument(
        "--inventory-mode",
        choices=("closed_inventory", "open_inventory"),
        default="closed_inventory",
    )
    observe_parser.add_argument(
        "--oracle-inventory",
        type=Path,
        help=(
            "Closed-track identity fixture. Only visible entity ids/categories "
            "are exposed to the VLM; roles, relations, instruction, and goal are not."
        ),
    )
    observe_parser.add_argument(
        "--replay-dir",
        type=Path,
        help="Revalidate a recorded run without making any API call.",
    )
    observe_parser.add_argument("--model")
    observe_parser.add_argument("--max-attempts", type=int, default=3)

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Score a raw closed-inventory candidate graph against explicit Oracle labels.",
    )
    evaluate_parser.add_argument("--candidate", required=True, type=Path)
    evaluate_parser.add_argument(
        "--oracle",
        type=Path,
        help="Unverified diagnostic mode only; formal runs must use --manifest.",
    )
    evaluate_parser.add_argument(
        "--manifest",
        type=Path,
        help="Hash-locked Week-2 manifest for strict formal evaluation.",
    )
    evaluate_parser.add_argument(
        "--manifest-scene",
        help="Scene id inside --manifest.",
    )
    evaluate_parser.add_argument(
        "--root",
        type=Path,
        help="Repository root used to verify all manifest assets.",
    )
    evaluate_parser.add_argument("--output", required=True, type=Path)

    verify_parser = subparsers.add_parser(
        "verify-week2",
        help="Validate the Week-2 manifest and hash-lock all input assets.",
    )
    verify_parser.add_argument("--manifest", required=True, type=Path)
    verify_parser.add_argument("--root", required=True, type=Path)
    return parser


def _closed_inventory_hints(path: Path) -> tuple[List[Dict[str, str]], Optional[str]]:
    oracle = load_oracle_scene(path)
    hints = []
    for entity in oracle.entities:
        if not entity.observed:
            continue
        if len(entity.categories) != 1:
            raise ValueError(
                "Closed-inventory fixtures need exactly one category for each "
                f"visible entity; {entity.id!r} has {entity.categories!r}"
            )
        hints.append({"id": entity.id, "category": entity.categories[0]})
    if not hints:
        raise ValueError("Closed-inventory fixture has no visible entities")
    return hints, oracle.source_task


def _run_observe(args: argparse.Namespace) -> int:
    closed_inventory = None
    source_task = args.source_task
    if args.oracle_inventory is not None:
        if args.inventory_mode != "closed_inventory":
            raise ValueError("--oracle-inventory is only valid for closed_inventory")
        closed_inventory, oracle_source_task = _closed_inventory_hints(
            args.oracle_inventory
        )
        if source_task is not None and oracle_source_task is not None:
            if source_task != oracle_source_task:
                raise ValueError("--source-task disagrees with --oracle-inventory")
        source_task = source_task or oracle_source_task
    if (
        args.inventory_mode == "closed_inventory"
        and closed_inventory is None
        and args.replay_dir is None
    ):
        raise ValueError(
            "closed_inventory requires --oracle-inventory unless --replay-dir "
            "supplies the recorded id/category hints"
        )

    agent = None
    if args.replay_dir is None:
        from unidomain.configs.llm import LLMAgentConfig
        from unidomain.configs.settings import config
        from unidomain.services.llm_agent import LLMAgent

        configured = config.task_planner.llm_model_config
        model_config = LLMAgentConfig(
            model=args.model or configured.model,
            kwargs=dict(configured.kwargs),
        )
        args.output.mkdir(parents=True, exist_ok=True)
        agent = LLMAgent(model_config, args.output)

    try:
        result = observe_image_only_candidates(
            args.image,
            args.output,
            scene_id=args.scene_id,
            source_task=source_task,
            inventory_mode=args.inventory_mode,
            closed_inventory=closed_inventory,
            agent=agent,
            replay_dir=args.replay_dir,
            max_validation_attempts=args.max_attempts,
        )
    finally:
        if agent is not None:
            agent.write_record(args.output / "usage.json")
    print(f"Raw candidate scene -> {result.candidate_scene_path}")
    print(f"Audit manifest -> {result.manifest_path}")
    return 0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_scene(manifest, scene_id: str) -> Week2SceneSpec:
    matches = [scene for scene in manifest.scenes if scene.scene_id == scene_id]
    if len(matches) != 1:
        raise ValueError(f"Unknown Week-2 manifest scene: {scene_id!r}")
    return matches[0]


def _verify_candidate_run_artifact(
    candidate_path: Path,
    prediction: RawVLMCandidateScene,
    scene: Week2SceneSpec,
    expected_image: Path,
) -> Tuple[Dict[str, object], str]:
    """Bind one candidate file to its successful observer run and image."""

    candidate = candidate_path.expanduser().resolve()
    run_dir = candidate.parent
    run_manifest_path = run_dir / "run_manifest.json"
    if not run_manifest_path.is_file():
        raise FileNotFoundError(
            f"Strict Week-2 evaluation requires {run_manifest_path}"
        )
    with run_manifest_path.open("r", encoding="utf-8") as file:
        run_manifest = json.load(file)
    if run_manifest.get("status") != "complete":
        raise ValueError("Strict Week-2 evaluation rejects a failed run manifest")

    relative_candidate = run_manifest.get("raw_candidate_scene_path")
    if not isinstance(relative_candidate, str) or not relative_candidate:
        raise ValueError("Successful run manifest has no raw_candidate_scene_path")
    recorded_candidate = (run_dir / relative_candidate).resolve()
    if not recorded_candidate.is_relative_to(run_dir):
        raise ValueError("Run manifest candidate path escapes its run directory")
    if recorded_candidate != candidate:
        raise ValueError("Candidate path does not match its run manifest")

    candidate_hash = _sha256_file(candidate)
    if run_manifest.get("raw_candidate_scene_sha256") != candidate_hash:
        raise ValueError("Candidate checksum does not match its run manifest")
    if run_manifest.get("image_sha256") != scene.image_sha256:
        raise ValueError("Run manifest image checksum does not match Week-2 manifest")
    run_image = run_manifest.get("image_path")
    if not isinstance(run_image, str) or Path(run_image).expanduser().resolve() != expected_image:
        raise ValueError("Run manifest image path does not match Week-2 manifest")
    if run_manifest.get("scene_id") != scene.scene_id:
        raise ValueError("Run manifest scene id does not match Week-2 manifest")
    if run_manifest.get("source_task") != scene.source_task:
        raise ValueError("Run manifest source task does not match Week-2 manifest")
    if run_manifest.get("inventory_mode") != "closed_inventory":
        raise ValueError("Formal Week-2 evaluation requires closed_inventory")

    if prediction.scene_id != scene.scene_id:
        raise ValueError("Candidate scene id does not match Week-2 manifest")
    if prediction.source_task != scene.source_task:
        raise ValueError("Candidate source task does not match Week-2 manifest")
    if prediction.input.image_sha256 != scene.image_sha256:
        raise ValueError("Candidate image checksum does not match Week-2 manifest")
    if Path(prediction.input.image).expanduser().resolve() != expected_image:
        raise ValueError("Candidate image path does not match Week-2 manifest")
    if prediction.input.inventory_mode != "closed_inventory":
        raise ValueError("Formal Week-2 evaluation requires closed_inventory")
    return run_manifest, candidate_hash


def _strict_evaluation_inputs(
    args: argparse.Namespace,
    prediction: RawVLMCandidateScene,
) -> Tuple[object, Sequence[Tuple[object, str, str]], Dict[str, object]]:
    if args.manifest is None or args.manifest_scene is None or args.root is None:
        raise ValueError(
            "Strict evaluation requires --manifest, --manifest-scene, and --root"
        )
    manifest_path = args.manifest.expanduser().resolve()
    manifest = load_week2_manifest(manifest_path)
    verified = verify_week2_assets(manifest, args.root)
    scene = _manifest_scene(manifest, args.manifest_scene)
    assets = verified[scene.scene_id]
    expected_image = Path(assets["image"]).resolve()
    expected_oracle = Path(assets["oracle"]).resolve()
    if args.oracle is not None and args.oracle.expanduser().resolve() != expected_oracle:
        raise ValueError("--oracle disagrees with the hash-locked Week-2 manifest")

    _, candidate_hash = _verify_candidate_run_artifact(
        args.candidate,
        prediction,
        scene,
        expected_image,
    )
    oracle = load_oracle_scene(expected_oracle)
    scored_relations = [relation.key() for relation in scene.scored_relations]
    strict_metadata: Dict[str, object] = {
        "verified": True,
        "manifest_sha256": _sha256_file(manifest_path),
        "scene_id": scene.scene_id,
        "gold_scope": scene.gold_scope,
        "image_sha256": scene.image_sha256,
        "candidate_sha256": candidate_hash,
        "oracle_sha256": scene.oracle_sha256,
        "scored_relation_count": len(scored_relations),
    }
    return oracle, scored_relations, strict_metadata


def _run_evaluate(args: argparse.Namespace) -> int:
    candidate_path = args.candidate.expanduser().resolve()
    prediction = RawVLMCandidateScene.model_validate_json(
        candidate_path.read_text(encoding="utf-8")
    )
    strict_args = (args.manifest, args.manifest_scene, args.root)
    if any(value is not None for value in strict_args):
        if not all(value is not None for value in strict_args):
            raise ValueError(
                "Pass --manifest, --manifest-scene, and --root together"
            )
        oracle, scored_relations, strict_metadata = _strict_evaluation_inputs(
            args,
            prediction,
        )
        report = evaluate_closed_inventory(
            prediction,
            oracle,
            scored_relations=scored_relations,
        )
    else:
        if args.oracle is None:
            raise ValueError(
                "Formal evaluation requires --manifest/--manifest-scene/--root; "
                "--oracle is retained only for unverified diagnostics"
            )
        print("WARNING: running unverified diagnostic evaluation via --oracle")
        oracle = load_oracle_scene(args.oracle)
        report = evaluate_closed_inventory(prediction, oracle)
        strict_metadata = {"verified": False}

    report_data = report.as_dict()
    report_data["strict_input_binding"] = strict_metadata
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Evaluation -> {args.output.resolve()}")
    for sample in report.samples:
        print(
            f"{sample.sample_id}: parent_top1={sample.direct_parent.top1_accuracy}, "
            f"edge_coverage={sample.ternary.coverage}, "
            f"multi_location={len(sample.structural.multi_location_subjects)}, "
            f"transitive_shortcuts={len(sample.structural.transitive_shortcuts)}"
        )
    return 0 if report.protocol.has_schema_valid_sample else 2


def _run_verify_week2(args: argparse.Namespace) -> int:
    manifest = load_week2_manifest(args.manifest)
    verified = verify_week2_assets(manifest, args.root)
    print(f"Verified {len(verified)} Week-2 scenes.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "observe":
        return _run_observe(args)
    if args.command == "evaluate":
        return _run_evaluate(args)
    if args.command == "verify-week2":
        return _run_verify_week2(args)
    result = oracle_phygraph_pipeline(
        oracle_scene_path=args.scene,
        meta_domain_path=args.domain,
        save_dir=args.output,
        observation_spec_path=args.spec,
        run_planner=args.command == "plan",
        reject_unsafe_observations=not getattr(args, "allow_unknown", False),
    )
    print(f"Compiled scene {result.compilation.scene_id} -> {result.save_dir}")
    if args.command == "plan":
        if result.plan_path is None:
            print("No plan found.")
            return 2
        print(f"Plan -> {result.save_dir / 'solution.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
