import json
from pathlib import Path

import pytest

from unidomain.phygraph import (
    CompilationError,
    IncompleteObservationError,
    build_observation_domain,
    load_observation_spec,
    oracle_phygraph_pipeline,
)
from unidomain.phygraph.cli import main as cli_main
from unidomain.phygraph.domain_adapter import _add_action_guard, _parse_sexpression

ROOT = Path(__file__).resolve().parents[2]
ORACLE_DIR = ROOT / "data" / "phygraph" / "oracle"
DOMAIN = ROOT / "data" / "meta_domain" / "meta_domain.json"


def _action_section(action_text, keyword):
    parsed = _parse_sexpression(action_text)
    expression = parsed[parsed.index(keyword) + 1]
    if expression[0] == "and":
        return expression[1:]
    return [expression]


def test_compile_only_writes_auditable_artifacts(tmp_path):
    source_domain_bytes = DOMAIN.read_bytes()
    result = oracle_phygraph_pipeline(
        ORACLE_DIR / "combination_16.json",
        DOMAIN,
        tmp_path,
        run_planner=False,
    )

    expected = {
        "phygraph.json",
        "observation_spec.json",
        "observation_domain.json",
        "derived_graph.json",
        "observation_trace.json",
        "compiled_problem.json",
        "problem.json",
        "problem.pddl",
        "domain.pddl",
        "summary.json",
    }
    assert expected.issubset({path.name for path in tmp_path.iterdir()})
    assert result.plan_path is None

    problem = json.loads((tmp_path / "problem.json").read_text(encoding="utf-8"))
    assert "(on_rack plate_red rack_right)" in problem["init"]
    assert "(on_table plate_red table1)" not in problem["init"]

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["phygraph"]["planner_invoked"] is False
    assert summary["phygraph"]["num_unknown"] == 0

    observation_domain = json.loads(
        (tmp_path / "observation_domain.json").read_text(encoding="utf-8")
    )
    assert "(intrinsic_stack_target ?o)" in observation_domain["predicates"]
    assert "(stable_support_root ?o)" in observation_domain["predicates"]
    assert "(valid_stack_context ?o)" in observation_domain["predicates"]
    stack = observation_domain["operators"]["stack"]
    stack_precondition = _action_section(stack, ":precondition")
    stack_effect = _action_section(stack, ":effect")
    assert ["intrinsic_stack_target", "?o2"] in stack_precondition
    assert ["valid_stack_context", "?o2"] in stack_precondition
    assert [
        "when",
        [
            "or",
            ["stable_support_root", "?o2"],
            [
                "and",
                ["intrinsic_stack_target", "?o2"],
                ["valid_stack_context", "?o2"],
            ],
        ],
        ["valid_stack_context", "?o1"],
    ] in stack_effect

    pick = observation_domain["operators"]["pick_from_rack"]
    assert ["clear", "?o"] in _action_section(pick, ":precondition")
    assert ["not", ["clear", "?o"]] in _action_section(pick, ":effect")
    assert ["not", ["valid_stack_context", "?o"]] in _action_section(
        pick, ":effect"
    )

    put_on_plate = observation_domain["operators"]["put_on_plate"]
    plate_precondition = _action_section(put_on_plate, ":precondition")
    plate_effect = _action_section(put_on_plate, ":effect")
    assert ["clear", "?p"] in plate_precondition
    assert ["not", ["=", "?o", "?p"]] in plate_precondition
    assert ["not", ["clear", "?p"]] in plate_effect
    assert ["clear", "?o"] in plate_effect

    remove_lid = observation_domain["operators"]["remove_lid"]
    assert ["clear", "?l"] in _action_section(remove_lid, ":precondition")
    assert ["clear", "?p"] in _action_section(remove_lid, ":effect")
    assert DOMAIN.read_bytes() == source_domain_bytes


def test_unknown_is_materialized_then_rejected_before_planner(tmp_path):
    with pytest.raises(IncompleteObservationError, match="classical domain"):
        oracle_phygraph_pipeline(
            ORACLE_DIR / "unknown_location_synthetic.json",
            DOMAIN,
            tmp_path,
            run_planner=True,
        )

    compiled = json.loads(
        (tmp_path / "compiled_problem.json").read_text(encoding="utf-8")
    )
    assert "(on_rack plate_red rack1)" in compiled["unknown"]
    assert (tmp_path / "observation_trace.json").is_file()


def test_domain_adapter_refuses_to_overwrite_source_domain():
    with pytest.raises(CompilationError, match="source meta-domain is immutable"):
        build_observation_domain(DOMAIN, load_observation_spec(), DOMAIN)


def test_domain_adapter_is_idempotent(tmp_path):
    first = build_observation_domain(
        DOMAIN,
        load_observation_spec(),
        tmp_path / "first.json",
    )
    second = build_observation_domain(
        first,
        load_observation_spec(),
        tmp_path / "second.json",
    )
    first_domain = json.loads(first.read_text(encoding="utf-8"))
    second_domain = json.loads(second.read_text(encoding="utf-8"))
    assert first_domain["operators"] == second_domain["operators"]
    assert list(second_domain["predicates"]).count("(intrinsic_stack_target ?o)") == 1
    assert list(second_domain["predicates"]).count("(stable_support_root ?o)") == 1


@pytest.mark.parametrize(
    "existing_condition",
    [
        "(not (intrinsic_stack_target ?o2))",
        "(or (intrinsic_stack_target ?o2) (clear ?o2))",
    ],
)
def test_guard_nested_under_not_or_does_not_replace_positive_conjunct(
    existing_condition,
):
    action = (
        "(:action stack :parameters (?r ?o1 ?o2) "
        f":precondition (and (holding ?r ?o1) {existing_condition}) "
        ":effect (on ?o1 ?o2))"
    )
    guarded = _add_action_guard(
        action,
        "stack",
        "intrinsic_stack_target",
        "?o2",
    )
    assert guarded.count("(intrinsic_stack_target ?o2)") == 2


def test_planning_relevant_unmapped_location_is_rejected(tmp_path):
    source = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    for entity in source["entities"]:
        if entity["id"] == "block_bottom":
            entity["roles"] = ["movable", "surface"]
    scene_path = tmp_path / "unsafe_scene.json"
    scene_path.write_text(json.dumps(source), encoding="utf-8")

    with pytest.raises(IncompleteObservationError, match="planning-relevant unmapped"):
        oracle_phygraph_pipeline(
            scene_path,
            DOMAIN,
            tmp_path / "output",
            run_planner=True,
        )


def test_context_adapter_rejects_unowned_conditional_support_effect(tmp_path):
    domain = json.loads(DOMAIN.read_text(encoding="utf-8"))
    action = domain["operators"]["place_on_table"]
    domain["operators"]["place_on_table"] = action.replace(
        "(on_table ?o ?t)",
        "(when (table ?t) (on_table ?o ?t))",
        1,
    )
    source = tmp_path / "conditional_domain.json"
    source.write_text(json.dumps(domain), encoding="utf-8")

    with pytest.raises(CompilationError, match="maintain stack context"):
        build_observation_domain(
            source,
            load_observation_spec(),
            tmp_path / "output.json",
        )


def test_context_adapter_requires_clear_action_invariant(tmp_path):
    spec = load_observation_spec().model_copy(deep=True)
    spec.clear_rule.maintain_action_invariant = False

    with pytest.raises(CompilationError, match="require the clear action invariant"):
        build_observation_domain(DOMAIN, spec, tmp_path / "output.json")


def test_domain_adapter_lints_custom_spec_before_writing(tmp_path):
    spec = load_observation_spec().model_copy(deep=True)
    spec.stack_context_guards[0].unary_base_location_predicates = ["on_table"]
    output = tmp_path / "output.json"

    with pytest.raises(CompilationError, match="maps 1 arguments to 'on_table'/2"):
        build_observation_domain(DOMAIN, spec, output)

    assert not output.exists()


def test_compile_cli_smoke(tmp_path):
    exit_code = cli_main(
        [
            "compile",
            "--scene",
            str(ORACLE_DIR / "combination_16.json"),
            "--domain",
            str(DOMAIN),
            "--output",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "compiled_problem.json").is_file()
