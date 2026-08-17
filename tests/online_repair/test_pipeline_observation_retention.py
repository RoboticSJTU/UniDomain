import json

from unidomain.task_planner.pipeline import _save_observation_pass


def test_normal_vlm_pass_is_retained_for_later_agreement_certificate(tmp_path):
    _save_observation_pass(
        problems=[
            (
                ["robot", "table1", "book1"],
                [
                    "(hand_free robot)",
                    "(table table1)",
                    "(on_table book1 table1)",
                ],
                "(and (on_table book1 table1))",
            )
        ],
        save_dir=tmp_path,
        pass_name="filter",
    )

    path = tmp_path / "perception_passes" / "filter_00.json"
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "objects": ["robot", "table1", "book1"],
        "init": [
            "(hand_free robot)",
            "(table table1)",
            "(on_table book1 table1)",
        ],
        "goal": "(and (on_table book1 table1))",
    }
