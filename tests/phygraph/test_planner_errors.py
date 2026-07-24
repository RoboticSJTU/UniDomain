import subprocess

import pytest

from unidomain.pddl.planner import PDDLPlanner


def _planner(monkeypatch, tmp_path):
    executable = tmp_path / "fast-downward.py"
    executable.write_text("# test stub\n", encoding="utf-8")
    monkeypatch.setenv("FAST_DOWNWARD_PATH", str(executable))
    return PDDLPlanner()


def test_planner_timeout_is_not_reported_as_unsolvable(monkeypatch, tmp_path):
    planner = _planner(monkeypatch, tmp_path)

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], timeout=1)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(TimeoutError, match="timed out"):
        planner.solve_pddl(
            tmp_path / "domain.pddl",
            tmp_path / "problem.pddl",
            tmp_path / "plan.txt",
        )


def test_planner_crash_is_not_reported_as_unsolvable(monkeypatch, tmp_path):
    planner = _planner(monkeypatch, tmp_path)

    def crash(*args, **kwargs):
        raise subprocess.CalledProcessError(
            2,
            args[0],
            output="driver output",
            stderr="bad input",
        )

    monkeypatch.setattr(subprocess, "run", crash)
    with pytest.raises(RuntimeError, match="exit code 2"):
        planner.solve_pddl(
            tmp_path / "domain.pddl",
            tmp_path / "problem.pddl",
            tmp_path / "plan.txt",
        )


def test_fast_downward_unsolvable_code_is_preserved_as_evidence(
    monkeypatch,
    tmp_path,
):
    planner = _planner(monkeypatch, tmp_path)

    def unsolvable(*args, **kwargs):
        raise subprocess.CalledProcessError(
            12,
            args[0],
            output=(
                "Completely explored state space -- no solution!\n"
            ),
        )

    monkeypatch.setattr(subprocess, "run", unsolvable)
    output = tmp_path / "plan.txt"
    planner.solve_pddl(
        tmp_path / "domain.pddl",
        tmp_path / "problem.pddl",
        output,
    )

    assert "no solution" in output.read_text(encoding="utf-8")


def test_incomplete_search_exit_is_not_reported_as_unsolvable(
    monkeypatch,
    tmp_path,
):
    planner = _planner(monkeypatch, tmp_path)

    def incomplete(*args, **kwargs):
        raise subprocess.CalledProcessError(
            12,
            args[0],
            output="Search stopped without proving unsolvability.\n",
        )

    monkeypatch.setattr(subprocess, "run", incomplete)
    with pytest.raises(RuntimeError, match="exit code 12"):
        planner.solve_pddl(
            tmp_path / "domain.pddl",
            tmp_path / "problem.pddl",
            tmp_path / "plan.txt",
        )


def test_parallel_planner_propagates_worker_failure(monkeypatch, tmp_path):
    planner = _planner(monkeypatch, tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("worker crash")

    monkeypatch.setattr(planner, "solve_pddl", fail)
    with pytest.raises(RuntimeError, match="worker crash"):
        planner.parallel_solve_pddl(
            [
                (
                    tmp_path / "domain.pddl",
                    tmp_path / "problem.pddl",
                    tmp_path / "plan.txt",
                )
            ]
        )
