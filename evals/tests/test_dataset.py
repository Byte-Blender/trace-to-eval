"""Sanity checks on the committed dataset (schema validation for CI)."""

from __future__ import annotations

from agent.tools import validate_read_only
from evals.runner import load_cases


def test_committed_cases_load_and_validate():
    cases = load_cases()
    assert len(cases) >= 20
    ids = [case.id for case in cases]
    assert len(ids) == len(set(ids))
    assert {"normal", "edge", "heldout"} <= {case.group for case in cases}


def test_reference_sql_is_read_only():
    for case in load_cases():
        if case.expected_sql:
            validate_read_only(case.expected_sql)


def test_judge_cases_have_a_rubric():
    for case in load_cases():
        if case.has_check("judge"):
            assert case.checks.get("judge_rubric"), f"{case.id} enables judge without a rubric"
