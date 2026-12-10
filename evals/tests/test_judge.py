"""Judge tests: binary verdicts, JSON parsing, caching."""

from __future__ import annotations

from agent.agent import AgentOutput
from agent.llm import MockLLM
from evals.graders.judge import Judge
from evals.schema import EvalCase

CASE = EvalCase(
    id="j1",
    question="How many orders are there?",
    expected_rows=[[4]],
    checks={"judge": True},
)
OUTPUT = AgentOutput(
    final_sql="SELECT COUNT(*) FROM orders",
    rows=[[4]],
    columns=["COUNT(*)"],
    answer_text="There are 4 orders.",
)


def test_judge_pass(tmp_path):
    llm = MockLLM(responses=['{"pass": true, "reason": "answer matches the rows"}'])
    verdict = Judge(llm, cache_path=tmp_path / "cache.json").grade(CASE, OUTPUT)
    assert verdict.passed
    assert "answer matches" in verdict.detail


def test_judge_fail(tmp_path):
    llm = MockLLM(responses=['{"pass": false, "reason": "invented a number"}'])
    verdict = Judge(llm, cache_path=tmp_path / "cache.json").grade(CASE, OUTPUT)
    assert not verdict.passed


def test_judge_caches_verdicts(tmp_path):
    llm = MockLLM(responses=['{"pass": true, "reason": "ok"}'])
    judge = Judge(llm, cache_path=tmp_path / "cache.json")
    assert judge.grade(CASE, OUTPUT).passed
    assert judge.grade(CASE, OUTPUT).passed
    assert len(llm.calls) == 1  # second call served from cache


def test_judge_fails_closed_on_garbage(tmp_path):
    llm = MockLLM(responses=["I cannot decide, 7 out of 10 maybe"])
    verdict = Judge(llm, cache_path=tmp_path / "cache.json").grade(CASE, OUTPUT)
    assert not verdict.passed
    assert "unparseable" in verdict.detail


def test_judge_parses_fenced_json(tmp_path):
    llm = MockLLM(responses=['```json\n{"pass": true, "reason": "fine"}\n```'])
    assert Judge(llm, cache_path=tmp_path / "cache.json").grade(CASE, OUTPUT).passed
