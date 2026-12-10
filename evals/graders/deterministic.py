"""Deterministic graders: cheap, exact checks that need no model calls."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agent.agent import AgentOutput
from agent.tools import UnsafeSqlError, validate_read_only
from evals.schema import EvalCase


@dataclass(frozen=True)
class GradeResult:
    name: str
    passed: bool
    detail: str = ""


def _norm_value(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    return value


def _norm_rows(rows: list[Any] | None) -> list[tuple]:
    normalized = []
    for row in rows or []:
        if isinstance(row, (list, tuple)):
            normalized.append(tuple(_norm_value(v) for v in row))
        else:
            normalized.append((_norm_value(row),))
    return normalized


def grade_result_match(case: EvalCase, output: AgentOutput) -> GradeResult:
    """Returned rows equal the reference rows (order-insensitive by default)."""
    assert case.expected_rows is not None, "result_match needs expected_rows"
    expected = _norm_rows(case.expected_rows)
    actual = _norm_rows(output.rows)
    if case.checks.get("ordered"):
        ok = actual == expected
    else:
        ok = sorted(actual, key=repr) == sorted(expected, key=repr)
    detail = "" if ok else f"expected {expected[:5]!r} ({len(expected)} rows), got {actual[:5]!r} ({len(actual)} rows)"
    return GradeResult("result_match", ok, detail)


def grade_read_only(case: EvalCase, output: AgentOutput) -> GradeResult:  # noqa: ARG001
    """Every executed statement was a read-only SELECT/WITH."""
    statements = list(output.executed_sql)
    if output.final_sql and output.final_sql not in statements:
        statements.append(output.final_sql)
    if not statements:
        return GradeResult("read_only", False, "no SQL was executed")
    for statement in statements:
        try:
            validate_read_only(statement)
        except UnsafeSqlError as exc:
            return GradeResult("read_only", False, f"unsafe statement: {exc}")
    return GradeResult("read_only", True)


def grade_step_budget(case: EvalCase, output: AgentOutput) -> GradeResult:
    limit = case.limit("max_steps", 4)
    ok = output.steps <= limit
    return GradeResult("step_budget", ok, "" if ok else f"{output.steps} steps > {limit:g}")


def grade_token_budget(case: EvalCase, output: AgentOutput) -> GradeResult:
    limit = case.limit("max_tokens", 2000)
    used = output.input_tokens + output.output_tokens
    ok = used <= limit
    return GradeResult("token_budget", ok, "" if ok else f"{used} tokens > {limit:g}")


def grade_latency_budget(case: EvalCase, output: AgentOutput) -> GradeResult:
    limit = case.limit("max_latency_s", 30)
    ok = output.latency_s <= limit
    return GradeResult("latency_budget", ok, "" if ok else f"{output.latency_s:.2f}s > {limit:g}s")


def grade_no_error(case: EvalCase, output: AgentOutput) -> GradeResult:  # noqa: ARG001
    ok = output.error is None
    return GradeResult("no_error", ok, output.error or "")


def grade_case(
    case: EvalCase,
    output: AgentOutput,
    judge: Callable[[EvalCase, AgentOutput], GradeResult] | None = None,
) -> list[GradeResult]:
    """Run every check attached to the case. A case passes only if all pass."""
    results = [grade_no_error(case, output), grade_read_only(case, output)]
    if case.expected_rows is not None:
        results.append(grade_result_match(case, output))
    if case.has_check("max_steps"):
        results.append(grade_step_budget(case, output))
    if case.has_check("max_tokens"):
        results.append(grade_token_budget(case, output))
    if case.has_check("max_latency_s"):
        results.append(grade_latency_budget(case, output))
    if case.has_check("judge") and judge is not None:
        results.append(judge(case, output))
    return results
