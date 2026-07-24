from pathlib import Path

import pytest

from unidomain.online_repair.cohort import load_and_verify_cohort

pytestmark = pytest.mark.dataset

ROOT = Path(__file__).resolve().parents[2]
COHORT = ROOT / "data/online_repair/week4_failure15_v1.json"


def test_failure15_and_regression85_are_exact_and_disjoint():
    manifest, tasks, regression = load_and_verify_cohort(COHORT, ROOT)

    assert len(tasks) == 100
    assert len(manifest.task_ids) == 15
    assert len(regression) == 85
    assert set(manifest.task_ids).isdisjoint(regression)
    assert set(manifest.task_ids) | regression == set(tasks)
    assert set(manifest.task_ids) == {
        "Desktop-16",
        "Desktop-17",
        "Desktop-18",
        "Desktop-19",
        "Desktop-20",
        "Kitchen-12",
        "Kitchen-13",
        "Combination-8",
        "Combination-16",
        "Combination-18",
        "Combination-19",
        "Combination-36",
        "Combination-38",
        "Combination-39",
        "Combination-40",
    }
