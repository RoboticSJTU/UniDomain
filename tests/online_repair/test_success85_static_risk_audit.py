import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.audit_success85_static_risk import (  # noqa: E402
    build_success85_static_risk_audit,
)


def test_success85_static_risk_partition_and_unmeasured_review_routes():
    report = build_success85_static_risk_audit(
        repository_root=ROOT,
        all100_audit_path=(
            ROOT
            / "outputs/online_repair/week5_v1/gate_audit_all100_v4.json"
        ),
        failure_cohort_path=(
            ROOT / "data/online_repair/week4_failure15_v1.json"
        ),
    )

    assert report["derivation"]["partition_verified"] is True
    assert report["summary"]["task_count"] == 85
    assert report["summary"]["route_counts"] == {
        "passthrough": 67,
        "targeted_goal_review": 8,
        "targeted_joint_review": 3,
        "targeted_physical_review": 7,
    }
    assert report["summary"]["route_group_counts"] == {
        "passthrough": 67,
        "review": 18,
    }
    assert report["summary"]["nominal_extra_vlm_calls_if_executed"] == 21
    assert report["summary"]["actual_extra_vlm_calls_executed_by_audit"] == 0
    assert report["summary"]["task_execution_success_count"] is None

    risks = report["non_passthrough_tasks"]
    assert [row["task_id"] for row in risks] == [
        "Kitchen-1",
        "Kitchen-2",
        "Kitchen-3",
        "Kitchen-4",
        "Kitchen-5",
        "Kitchen-9",
        "Combination-11",
        "Combination-12",
        "Combination-13",
        "Combination-14",
        "Combination-15",
        "Combination-17",
        "Combination-25",
        "Combination-26",
        "Combination-27",
        "Combination-28",
        "Combination-29",
        "Combination-30",
    ]
    assert all(
        row["static_status"] == "REVIEW_REQUIRED_UNTESTED"
        and row["regression_risk_status"] == "UNRESOLVED_STATIC_RISK"
        and row["extra_vlm"]["executed_by_this_audit"] is False
        and row["extra_vlm"]["actual_call_count"] is None
        and row["extra_vlm"]["outcome_unmeasured"] is True
        and row["task_execution_repeated"] is False
        and row["execution_success_verified"] is False
        for row in risks
    )
