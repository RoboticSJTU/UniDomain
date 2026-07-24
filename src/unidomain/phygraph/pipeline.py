"""Oracle PhyGraph pipeline that bypasses VLM problem generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from unidomain.pddl.generator import domain2file, problem2file
from unidomain.pddl.io import save_problem
from unidomain.phygraph.compiler import (
    compile_oracle_scene,
    load_observation_spec,
    load_oracle_scene,
)
from unidomain.phygraph.domain_adapter import build_observation_domain
from unidomain.phygraph.schemas import CompiledOracleProblem
from unidomain.schemas.typings import Paths


class IncompleteObservationError(RuntimeError):
    """Raised when Week-1 classical planning would collapse unknown into false."""


@dataclass(frozen=True)
class OraclePipelineResult:
    """Artifacts returned by the Oracle wrapper."""

    compilation: CompiledOracleProblem
    save_dir: Path
    plan_path: Optional[Path]


def _clear_previous_run_artifacts(output_dir: Path) -> None:
    """Remove only exact planner artifacts owned by this single-problem wrapper."""

    relative_paths = [
        "solution.txt",
        "summary.json",
        "results-0/domain.pddl",
        "results-0/problem.pddl",
        "results-0/problem.json",
        "results-0/outputs.txt",
    ]
    for relative_path in relative_paths:
        path = output_dir / relative_path
        if path.is_file() or path.is_symlink():
            path.unlink()


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def _update_summary(path: Path, compilation: CompiledOracleProblem, planned: bool) -> None:
    summary = {}
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as file:
                summary = json.load(file)
        except json.JSONDecodeError:
            summary = {}
    summary["phygraph"] = {
        "scene_id": compilation.scene_id,
        "num_objects": len(compilation.objects),
        "num_init_atoms": len(compilation.init),
        "num_known_false": len(compilation.known_false),
        "num_unknown": len(compilation.unknown),
        "num_unmapped_true_relations": len(compilation.unmapped_true_relations),
        "num_unmapped_unknown_relations": len(compilation.unmapped_unknown_relations),
        "num_unmapped_planning_relevant": len(compilation.unmapped_planning_relevant),
        "planner_invoked": planned,
    }
    _write_json(path, summary)


def oracle_phygraph_pipeline(
    oracle_scene_path: Paths,
    meta_domain_path: Paths,
    save_dir: Paths,
    observation_spec_path: Optional[Paths] = None,
    run_planner: bool = True,
    reject_unsafe_observations: bool = True,
) -> OraclePipelineResult:
    """Compile an Oracle physical graph and optionally call Fast Downward.

    This entry point never calls the VLM problem generator or the original
    predicate-filtering stage.  It writes normalized, auditable intermediates
    before planning so that a rejected unknown scene can still be inspected.
    """

    output_dir = Path(save_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _clear_previous_run_artifacts(output_dir)
    domain_path = Path(meta_domain_path).expanduser().resolve()
    if domain_path.suffix.lower() != ".json":
        raise ValueError("meta_domain_path must point to UniDomain's JSON domain")
    if not domain_path.is_file():
        raise FileNotFoundError(domain_path)

    scene = load_oracle_scene(oracle_scene_path)
    observation_spec = load_observation_spec(observation_spec_path)
    observation_domain_path = output_dir / "observation_domain.json"
    build_observation_domain(domain_path, observation_spec, observation_domain_path)
    compilation = compile_oracle_scene(scene, observation_domain_path, observation_spec)

    _write_json(
        output_dir / "phygraph.json",
        scene.model_dump(mode="json", exclude_none=True),
    )
    _write_json(
        output_dir / "observation_spec.json",
        observation_spec.model_dump(mode="json"),
    )
    _write_json(
        output_dir / "derived_graph.json",
        compilation.derived.model_dump(mode="json"),
    )
    _write_json(
        output_dir / "observation_trace.json",
        [entry.model_dump(mode="json") for entry in compilation.trace],
    )
    _write_json(
        output_dir / "compiled_problem.json",
        compilation.model_dump(mode="json", exclude={"trace", "derived"}),
    )

    problem_json_path = output_dir / "problem.json"
    save_problem(*compilation.as_problem(), problem_json_path)
    problem2file(problem_json_path, output_dir / "problem.pddl")
    domain2file(observation_domain_path, output_dir / "domain.pddl")

    summary_path = output_dir / "summary.json"
    if not run_planner:
        _update_summary(summary_path, compilation, planned=False)
        return OraclePipelineResult(compilation, output_dir, None)

    unsafe_observations = list(compilation.unknown)
    unsafe_observations.extend(compilation.unmapped_planning_relevant)
    if reject_unsafe_observations and unsafe_observations:
        _update_summary(summary_path, compilation, planned=False)
        unknown = "\n".join(f"  - {atom}" for atom in unsafe_observations)
        raise IncompleteObservationError(
            "Week-1 Oracle planning rejects unknown or planning-relevant unmapped "
            f"observations because the classical domain cannot represent them safely:\n{unknown}"
        )

    # Imported lazily so compile-only usage does not require Fast Downward.
    from unidomain.task_planner.planning import planning

    best_plan = planning(observation_domain_path, [compilation.as_problem()], output_dir)
    plan_path = Path(best_plan) if best_plan is not None else None
    solution_path = output_dir / "solution.txt"
    if plan_path is None:
        solution_path.write_text("No solution found.\n", encoding="utf-8")
    else:
        solution_path.write_text(plan_path.read_text(encoding="utf-8"), encoding="utf-8")

    _update_summary(summary_path, compilation, planned=True)
    return OraclePipelineResult(compilation, output_dir, plan_path)
