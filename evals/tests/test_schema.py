"""Schema and dataset loader tests."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from evals.runner import load_cases
from evals.schema import EvalCase


def test_valid_case():
    case = EvalCase(
        id="normal_001",
        question="How many customers?",
        expected_rows=[[40]],
        tags=["wrong_aggregation"],
        group="normal",
        checks={"max_steps": 3},
    )
    assert case.limit("max_steps", 4) == 3


def test_invalid_id():
    with pytest.raises(ValidationError):
        EvalCase(id="Has Spaces", question="q")


def test_tags_are_normalized():
    case = EvalCase(id="c1", question="q", tags=[" Wrong_Join "])
    assert case.tags == ["wrong_join"]


def test_empty_tag_rejected():
    with pytest.raises(ValidationError):
        EvalCase(id="c1", question="q", tags=["  "])


def test_invalid_group():
    with pytest.raises(ValidationError):
        EvalCase(id="c1", question="q", group="other")


def test_load_cases_and_duplicate_detection(tmp_path):
    good = {"id": "dup", "question": "q", "group": "normal"}
    file = tmp_path / "cases.jsonl"
    file.write_text("\n".join([json.dumps(good), "# comment", "", json.dumps(good)]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case id"):
        load_cases([file])


def test_load_cases_reports_line_numbers(tmp_path):
    file = tmp_path / "cases.jsonl"
    file.write_text('{"id": "ok", "question": "q"}\n{"bad": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="cases.jsonl:2"):
        load_cases([file])
