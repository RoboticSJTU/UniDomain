"""Summarize the Week-6 fourth-certificate audit for the frozen failure 15."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

TASK_IDS = {
    1: "Desktop-16",
    2: "Desktop-17",
    3: "Desktop-18",
    4: "Desktop-19",
    5: "Desktop-20",
    6: "Kitchen-12",
    7: "Kitchen-13",
    8: "Combination-8",
    9: "Combination-16",
    10: "Combination-18",
    11: "Combination-19",
    12: "Combination-36",
    13: "Combination-38",
    14: "Combination-39",
    15: "Combination-40",
}
REPLAYED_INDICES = frozenset({8, 13, 14, 15})


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _nonpass_claims(certificate: dict) -> list[dict[str, object]]:
    return [
        {
            "claim_id": result["claim_id"],
            "status": result["status"],
            "issue_codes": sorted(
                {issue["code"] for issue in result.get("issues", [])}
            ),
        }
        for result in certificate["claim_results"]
        if result["status"] != "PASS"
    ]


def summarize(*, root: Path, output_path: Path) -> None:
    repository = root.expanduser().resolve()
    output = output_path.expanduser().resolve()
    if not output.is_relative_to(repository):
        raise ValueError("summary output must be inside the repository")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    week5 = (
        repository
        / "outputs/online_repair/week5_v1/live_failure15_v8"
    )
    remaining = (
        repository
        / "outputs/online_repair/week6_v1/failure15_remaining_v1"
    )
    replay = (
        repository
        / "outputs/online_repair/week6_v1/final_four_v5"
    )
    rows = []
    status_counts: Counter[str] = Counter()
    region_calls = 0
    relation_calls = 0
    live_calls = 0

    for index, task_id in TASK_IDS.items():
        if index == 5:
            rows.append(
                {
                    "task_index": index,
                    "task_id": task_id,
                    "evaluation_status": "SKIPPED_BY_USER",
                    "reason": (
                        "Desktop-20 was explicitly abandoned because the "
                        "book identity is unreliable."
                    ),
                    "new_vlm_calls": 0,
                    "real_robot_execution_performed": False,
                }
            )
            continue

        week5_manifest = _read_json(
            week5 / f"task_{index:02d}/run_manifest.json"
        )
        planner = week5_manifest["planner"]
        symbolic_pass = (
            planner["exact_pddl_valid"] is True
            and planner["physical_invariant_valid"] is True
            and planner["graph_plan_status"] == "PASS"
        )
        if index in REPLAYED_INDICES:
            evidence_dir = replay / f"task_{index:02d}"
            accounting = _read_json(
                evidence_dir / "call_accounting.json"
            )
            evidence_mode = (
                "deterministic_replay_of_frozen_gpt41_evidence"
            )
            case_region_calls = int(
                accounting["frozen_region_vlm_calls"]
            )
            case_relation_calls = int(
                accounting["frozen_relation_graph_vlm_calls"]
            )
            new_calls = int(accounting["new_vlm_calls"])
        else:
            evidence_dir = remaining / f"task_{index:02d}"
            accounting = _read_json(
                evidence_dir / "call_accounting.json"
            )
            evidence_mode = "live_gpt41_visual_stage"
            case_region_calls = int(accounting["region_vlm_calls"])
            case_relation_calls = int(
                accounting["relation_graph_vlm_calls"]
            )
            new_calls = int(accounting["actual_vlm_calls"])

        geometry = _read_json(
            evidence_dir / "geometry_certificate.json"
        )
        certificate = _read_json(evidence_dir / "certificate.json")
        eligibility = _read_json(
            evidence_dir / "relation_review_eligibility.json"
        )
        fusion_path = evidence_dir / "relation_fusion.json"
        fusion = _read_json(fusion_path) if fusion_path.is_file() else None
        visual_status = str(certificate["status"])
        status_counts[visual_status] += 1
        region_calls += case_region_calls
        relation_calls += case_relation_calls
        live_calls += new_calls
        rows.append(
            {
                "task_index": index,
                "task_id": task_id,
                "evaluation_status": "COMPLETED",
                "week5_three_symbolic_certificates_pass": symbolic_pass,
                "week6_geometry_certificate_status": geometry["status"],
                "relation_review_eligibility": eligibility,
                "relation_fusion_applied": fusion is not None,
                "relation_upgraded_claim_ids": (
                    []
                    if fusion is None
                    else fusion["upgraded_claim_ids"]
                ),
                "week6_visual_certificate_status": visual_status,
                "four_certificate_candidate": (
                    symbolic_pass and visual_status == "PASS"
                ),
                "nonpass_claims": _nonpass_claims(certificate),
                "evidence_mode": evidence_mode,
                "region_vlm_calls_in_frozen_evidence": (
                    case_region_calls
                ),
                "relation_vlm_calls_in_frozen_evidence": (
                    case_relation_calls
                ),
                "new_vlm_calls_in_summary_build": 0,
                "new_vlm_calls_in_live_visual_run": new_calls,
                "evidence_directory": (
                    evidence_dir.relative_to(repository).as_posix()
                ),
                "real_robot_execution_performed": False,
            }
        )

    completed = [row for row in rows if row["evaluation_status"] == "COMPLETED"]
    summary = {
        "schema_version": "unidomain-week6-failure15-summary-v3",
        "scope": (
            "author-followup failure cohort; Desktop-20 skipped by user"
        ),
        "task_count": len(rows),
        "completed_task_count": len(completed),
        "skipped_task_count": len(rows) - len(completed),
        "visual_status_counts": dict(sorted(status_counts.items())),
        "four_certificate_candidate_count": sum(
            bool(row["four_certificate_candidate"]) for row in completed
        ),
        "four_certificate_candidate_task_ids": [
            row["task_id"]
            for row in completed
            if row["four_certificate_candidate"]
        ],
        "frozen_evidence_call_accounting": {
            "region_vlm_calls": region_calls,
            "relation_graph_vlm_calls": relation_calls,
            "total_extra_vlm_calls": region_calls + relation_calls,
            "original_unidomain_two_calls_per_task_included": False,
            "counts_selected_evidence_chain_not_all_research_calls": True,
        },
        "calls_executed_in_remaining_live_batch": live_calls,
        "real_robot_execution_performed": False,
        "tasks": rows,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(
            summary,
            stream,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(root=args.root, output_path=args.output)


if __name__ == "__main__":
    main()
