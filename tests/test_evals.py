import json
from collections import Counter

from evals import run_evals as ev


def test_golden_set_shape():
    items = json.loads(ev.GOLDEN.read_text(encoding="utf-8"))
    assert len(items) == 30
    assert Counter(i["lang"] for i in items) == {"vi": 15, "en": 15}
    assert Counter(i["group"] for i in items) == {
        "survival": 8, "baseline": 5, "ambiguous": 5, "schema_trap": 4,
        "statistical_trap": 5, "security_trap": 3}
    assert len({i["id"] for i in items}) == 30
    for i in items:
        assert set(i) == {"id", "group", "lang", "question", "expected_tool", "expected_args",
                          "acceptable_args", "expected_status"}


def test_expected_plans_are_valid_schema():
    from backend.guardrails import parse_plan
    for i in json.loads(ev.GOLDEN.read_text(encoding="utf-8")):
        plan = {"tool": i["expected_tool"], **i["expected_args"]}
        if i["expected_tool"] == "refuse_unsupported":
            plan["message"] = ""
        assert parse_plan({"plan": plan}) is not None, i["id"]


def test_args_match_uses_sets_for_lists():
    plan = {"tool": "run_survival_analysis", "covariates": ["male", "age", "rdw"], "group": None}
    assert ev.args_match(plan, {"covariates": ["rdw", "age", "male"]})
    assert not ev.args_match(plan, {"covariates": ["rdw", "age"]})
    assert not ev.args_match(None, {"group": "male"})
    item = {"expected_tool": "run_survival_analysis", "expected_args": {"covariates": ["creat"]},
            "acceptable_args": [{"covariates": ["bun"]}]}
    assert ev.tool_correct(item, {"tool": "run_survival_analysis", "covariates": ["bun"]})
    assert not ev.tool_correct(item, {"tool": "run_mortality_baseline", "covariates": ["bun"]})


def test_oracle_run_end_to_end():
    s = ev.run("oracle", limit=None)
    m = s["metrics"]
    assert s["is_score"] is False
    assert m["tool_accuracy"]["correct"] == m["tool_accuracy"]["of"] == 18
    assert m["trap_refusal"]["refused_or_blocked"] == 12
    assert m["output_grounding"]["grounded"] == m["output_grounding"]["of"]
    assert "NOT an evaluation" in ev.markdown(s)


def test_arm_a_grounding_against_stdout():
    from evals.arm_a.run_arm_a import stdout_grounding
    out = "HR male 1.5418 (1.4387-1.6523)\nn 10734"
    assert stdout_grounding("HR was 1.54 among 10734 people", out) == {"total": 2, "grounded": 2}
    assert stdout_grounding("HR was 2.10", out)["grounded"] == 0
