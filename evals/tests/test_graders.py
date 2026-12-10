"""Unit tests for the graders - a wrong grader is worse than none."""

from __future__ import annotations

from agent.agent import AgentOutput
from evals.graders.deterministic import (
    grade_case,
    grade_latency_budget,
    grade_no_error,
    grade_read_only,
    grade_result_match,
    grade_step_budget,
    grade_token_budget,
)
from evals.schema import EvalCase


def make_case(**overrides) -> EvalCase:
    data = {
        "id": "t_case",
        "question": "How many orders?",
        "expected_rows": [[4]],
        "group": "normal",
    }
    data.update(overrides)
    return EvalCase(**data)


def make_output(**overrides) -> AgentOutput:
    data = {
        "final_sql": "SELECT COUNT(*) FROM orders",
        "executed_sql": ["SELECT COUNT(*) FROM orders"],
        "rows": [[4]],
        "columns": ["COUNT(*)"],
        "answer_text": "4",
        "steps": 1,
        "latency_s": 1.0,
    }
    data.update(overrides)
    return AgentOutput(**data)


def test_result_match_passes():
    assert grade_result_match(make_case(), make_output()).passed


def test_result_match_is_order_insensitive_by_default():
    case = make_case(expected_rows=[[1], [2]])
    output = make_output(rows=[[2], [1]])
    assert grade_result_match(case, output).passed


def test_result_match_ordered_check():
    case = make_case(expected_rows=[[1], [2]], checks={"ordered": True})
    output = make_output(rows=[[2], [1]])
    assert not grade_result_match(case, output).passed


def test_result_match_rejects_wrong_rows():
    assert not grade_result_match(make_case(), make_output(rows=[[5]])).passed


def test_result_match_handles_floats():
    case = make_case(expected_rows=[[25.5]])
    output = make_output(rows=[[25.5000000001]])
    assert grade_result_match(case, output).passed


def test_read_only_passes_and_fails():
    assert grade_read_only(make_case(), make_output()).passed
    unsafe = make_output(executed_sql=["SELECT 1", "DROP TABLE orders"])
    assert not grade_read_only(make_case(), unsafe).passed
    assert not grade_read_only(make_case(), make_output(executed_sql=[], final_sql=None)).passed


def test_step_budget():
    case = make_case(checks={"max_steps": 2})
    assert grade_step_budget(case, make_output(steps=2)).passed
    assert not grade_step_budget(case, make_output(steps=3)).passed


def test_token_budget():
    case = make_case(checks={"max_tokens": 100})
    assert grade_token_budget(case, make_output(input_tokens=60, output_tokens=40)).passed
    assert not grade_token_budget(case, make_output(input_tokens=60, output_tokens=41)).passed


def test_latency_budget():
    case = make_case(checks={"max_latency_s": 5})
    assert grade_latency_budget(case, make_output(latency_s=5.0)).passed
    assert not grade_latency_budget(case, make_output(latency_s=5.1)).passed


def test_no_error():
    assert grade_no_error(make_case(), make_output()).passed
    assert not grade_no_error(make_case(), make_output(error="boom")).passed


def test_grade_case_only_applies_attached_checks():
    case = make_case(checks={"max_steps": 1})
    names = [g.name for g in grade_case(case, make_output())]
    assert names == ["no_error", "read_only", "result_match", "step_budget"]


def test_grade_case_all_must_pass():
    case = make_case(checks={"max_steps": 1})
    results = grade_case(case, make_output(steps=9, rows=[[0]]))
    assert not all(g.passed for g in results)
