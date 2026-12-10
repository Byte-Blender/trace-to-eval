"""The text-to-SQL agent under test.

Public interface used by the eval harness:

    run_agent(case_input: dict, config: AgentConfig) -> AgentOutput

The harness knows nothing about the internals; swapping in another agent
means providing another `run_agent` with the same contract.
"""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field

from agent.config import AgentConfig, load_prompt
from agent.llm import BaseLLM, LLMMessage, get_llm
from agent.tools import SqlExecutionError, UnsafeSqlError, run_sql
from observability.otel import get_tracer, mark_error, set_attributes

MAX_SCHEMA_CHARS = 6000


class AgentOutput(BaseModel):
    """Everything a run returns. Serializable for replay and grading."""

    final_sql: str | None = None
    rows: list[list] | None = None
    columns: list[str] = Field(default_factory=list)
    answer_text: str = ""
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None
    trace_id: str = ""
    executed_sql: list[str] = Field(default_factory=list)


def describe_schema(db_path: Path) -> str:
    """Compact schema text: table(columns with types) for every user table."""
    uri = f"file:{Path(db_path).as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        lines = []
        for table in tables:
            cols = conn.execute(f"PRAGMA table_info('{table}')").fetchall()
            col_text = ", ".join(f"{c[1]} {c[2]}" for c in cols)
            lines.append(f"{table}({col_text})")
        schema = "\n".join(lines)
    finally:
        conn.close()
    return schema[:MAX_SCHEMA_CHARS]


_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_SQL_PREFIX = re.compile(r"^\s*SQL\s*:\s*", re.IGNORECASE)


def extract_sql(text: str) -> str | None:
    """Pull one SQL statement out of a model reply, tolerating fences and prose."""
    match = _FENCE.search(text)
    candidate = match.group(1) if match else _SQL_PREFIX.sub("", text)
    candidate = candidate.strip()
    if not candidate:
        return None
    # If there is prose around the query, keep from the first SELECT/WITH.
    start = re.search(r"(?is)\b(select|with)\b", candidate)
    if not start:
        return None
    candidate = candidate[start.start():].strip()
    candidate = candidate.rstrip().rstrip(";").strip()
    return candidate or None


def _answer_text(rows: list[list] | None, columns: list[str], error: str | None) -> str:
    if error:
        return f"Could not answer the question: {error}"
    if rows is None:
        return "No query was executed."
    if not rows:
        return "The query returned no rows."
    if len(rows) == 1 and len(columns) == 1:
        return f"{columns[0]}: {rows[0][0]}"
    preview = "; ".join(
        ", ".join(f"{c}={v}" for c, v in zip(columns, row, strict=True)) for row in rows[:3]
    )
    suffix = f" (showing 3 of {len(rows)})" if len(rows) > 3 else ""
    return f"{len(rows)} row(s): {preview}{suffix}"


def run_agent(
    case_input: dict,
    config: AgentConfig,
    llm: BaseLLM | None = None,
) -> AgentOutput:
    """Plan -> Act -> Answer with bounded retries. Emits OpenTelemetry spans."""
    question = case_input["question"]
    llm = llm or get_llm(config.model)
    tracer = get_tracer()
    started = time.perf_counter()

    input_tokens = 0
    output_tokens = 0
    steps = 0
    final_sql: str | None = None
    rows: list[list] | None = None
    columns: list[str] = []
    executed: list[str] = []
    error: str | None = None

    with tracer.start_as_current_span("agent.run") as span:
        set_attributes(
            span,
            {
                "agent.name": "text-to-sql",
                "prompt.version": config.prompt_version,
                "model.name": llm.model,
                "case.id": case_input.get("id"),
                "agent.question": question,
                "db.path": str(config.db_path),
            },
        )
        schema = describe_schema(config.db_path)
        prompt = load_prompt(config.prompt_version).format(schema=schema, question=question)
        messages: list[LLMMessage] = [LLMMessage(role="system", content=prompt)]

        for step in range(1, config.max_steps + 1):
            steps = step
            with tracer.start_as_current_span("llm.chat") as llm_span:
                set_attributes(llm_span, {"llm.step": step, "llm.model": llm.model})
                response = llm.complete(
                    messages,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                )
                input_tokens += response.input_tokens
                output_tokens += response.output_tokens
                set_attributes(
                    llm_span,
                    {
                        "llm.input_tokens": response.input_tokens,
                        "llm.output_tokens": response.output_tokens,
                        "llm.latency_s": round(response.latency_s, 3),
                    },
                )

            sql = extract_sql(response.text)
            if sql is None:
                messages.append(LLMMessage(role="assistant", content=response.text))
                messages.append(
                    LLMMessage(
                        role="user",
                        content="I could not find a SQL query in your reply. "
                        "Return exactly one query inside a ```sql code block.",
                    )
                )
                error = "model returned no SQL"
                continue

            with tracer.start_as_current_span("sql.execute") as sql_span:
                set_attributes(sql_span, {"sql.text": sql, "sql.attempt": step})
                try:
                    result = run_sql(sql, config.db_path, row_limit=config.row_limit)
                except (UnsafeSqlError, SqlExecutionError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    mark_error(sql_span, exc)
                    messages.append(LLMMessage(role="assistant", content=response.text))
                    messages.append(
                        LLMMessage(
                            role="user",
                            content=f"That query failed: {exc}\n"
                            "Fix it and return exactly one read-only SQL query.",
                        )
                    )
                    continue

                final_sql = result.sql
                rows = result.rows
                columns = result.columns
                executed.append(result.sql)
                error = None
                set_attributes(sql_span, {"sql.row_count": result.row_count})
                break

        if final_sql is None and error is None:
            error = "step budget exhausted without a successful query"

        latency = round(time.perf_counter() - started, 3)
        set_attributes(
            span,
            {
                "agent.steps": steps,
                "agent.error": error,
                "llm.input_tokens": input_tokens,
                "llm.output_tokens": output_tokens,
                "agent.latency_s": latency,
            },
        )
        if error:
            span.set_status(Status(StatusCode.ERROR, error))
            span.set_attribute("agent.success", False)
        else:
            span.set_attribute("agent.success", True)
        trace_id = format(span.get_span_context().trace_id, "032x")

    return AgentOutput(
        final_sql=final_sql,
        rows=rows,
        columns=columns,
        answer_text=_answer_text(rows, columns, error),
        steps=steps,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_s=latency,
        error=error,
        trace_id=trace_id,
        executed_sql=executed,
    )


if __name__ == "__main__":  # quick manual run: python -m agent.agent "How many customers?"
    import sys

    _question = " ".join(sys.argv[1:]) or input("Question: ")
    print(run_agent({"question": _question}, AgentConfig()).model_dump_json(indent=2))
