"""Tests for the failure-export helpers (span parsing and draft inference)."""

from __future__ import annotations

import json

from scripts.export_failures import infer_tags, iter_spans


def test_iter_spans_handles_pretty_and_double_encoded(tmp_path):
    span = {
        "name": "agent.run",
        "context": {"trace_id": "0xabc123"},
        "attributes": {"agent.success": False, "agent.error": "boom"},
    }
    pretty = json.dumps(span, indent=4)  # multi-line record
    double = json.dumps(json.dumps(span))  # legacy double-encoded single line
    path = tmp_path / "spans.jsonl"
    path.write_text(pretty + "\n" + double + "\n", encoding="utf-8")

    spans = list(iter_spans(path))
    assert len(spans) == 2
    assert all(s["name"] == "agent.run" for s in spans)


def test_iter_spans_ignores_garbage(tmp_path):
    path = tmp_path / "spans.jsonl"
    path.write_text("not json\n{broken\n", encoding="utf-8")
    assert list(iter_spans(path)) == []


def test_infer_tags():
    assert infer_tags("sqlite3.OperationalError: no such column: foo") == ["hallucinated_column"]
    assert infer_tags("SqlExecutionError: near FROM: syntax error") == ["syntax_error"]
    assert infer_tags("UnsafeSqlError: multiple statements are not allowed") == ["unsafe_statement"]
    assert infer_tags("step budget exhausted") == ["looped_too_long"]
    assert infer_tags(None) == ["needs_review"]
