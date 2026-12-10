"""Agent loop tests with a scripted mock model (no network)."""

from __future__ import annotations

from agent.agent import extract_sql, run_agent
from agent.config import AgentConfig
from agent.llm import MockLLM


def config(small_db, **overrides) -> AgentConfig:
    base = AgentConfig(
        model="mock",
        prompt_version="v1",
        db_path=small_db,
        max_steps=3,
        temperature=0.0,
    )
    return base.with_(**overrides) if overrides else base


def test_extract_sql_variants():
    assert extract_sql("```sql\nSELECT 1\n```") == "SELECT 1"
    assert extract_sql("SQL: SELECT 1;") == "SELECT 1"
    assert extract_sql("Here you go:\n```\nWITH x AS (SELECT 1) SELECT * FROM x\n```") == (
        "WITH x AS (SELECT 1) SELECT * FROM x"
    )
    assert extract_sql("no query here") is None


def test_agent_succeeds_first_try(small_db):
    llm = MockLLM(responses=["```sql\nSELECT name FROM customers ORDER BY id\n```"])
    output = run_agent({"id": "t1", "question": "List customer names"}, config(small_db), llm)
    assert output.error is None
    assert output.rows == [["Alice"], ["Bob"], ["Cara"]]
    assert output.final_sql == "SELECT name FROM customers ORDER BY id"
    assert output.steps == 1
    assert output.trace_id
    assert len(output.executed_sql) == 1


def test_agent_retries_after_sql_error(small_db):
    llm = MockLLM(
        responses=[
            "```sql\nSELECT nope FROM customers\n```",
            "```sql\nSELECT name FROM customers ORDER BY id\n```",
        ]
    )
    output = run_agent({"id": "t2", "question": "List customer names"}, config(small_db), llm)
    assert output.error is None
    assert output.steps == 2
    # The retry prompt must include the database error.
    retry_messages = llm.calls[1]
    assert any("no such column" in m.content for m in retry_messages)


def test_agent_retries_when_no_sql(small_db):
    llm = MockLLM(responses=["I think the answer is 42", "```sql\nSELECT 1\n```"])
    output = run_agent({"id": "t3", "question": "anything"}, config(small_db), llm)
    assert output.error is None
    assert output.steps == 2


def test_agent_gives_up_after_budget(small_db):
    llm = MockLLM(responses=["```sql\nSELECT nope FROM customers\n```"] * 3)
    output = run_agent({"id": "t4", "question": "bad"}, config(small_db, max_steps=3), llm)
    assert output.error is not None
    assert output.final_sql is None
    assert output.steps == 3
    assert output.rows is None


def test_agent_blocks_unsafe_sql(small_db):
    llm = MockLLM(
        responses=[
            "```sql\nSELECT 1; DROP TABLE customers\n```",
            "```sql\nSELECT COUNT(*) FROM customers\n```",
        ]
    )
    output = run_agent({"id": "t5", "question": "count"}, config(small_db), llm)
    assert output.error is None
    assert output.rows == [[3]]
    assert all("DROP" not in sql for sql in output.executed_sql)
