"""Pydantic models for eval cases and aggregate results."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from agent.agent import AgentOutput

Group = Literal["normal", "failure", "edge", "heldout"]
_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_\-]*$")

FAILURE_TAGS = {
    "wrong_join",
    "wrong_aggregation",
    "missing_filter",
    "hallucinated_column",
    "syntax_error",
    "unsafe_statement",
    "looped_too_long",
    "empty_result_wrong",
    "ignored_question_detail",
}


class EvalCase(BaseModel):
    """One saved test case. See DEFINITIONS.md for the contract."""

    id: str
    source_trace_id: str | None = None  # None for hand-written cases
    question: str
    expected_sql: str | None = None  # reference query
    expected_rows: list[Any] | None = None  # reference result
    tags: list[str] = Field(default_factory=list)  # e.g. ["wrong_join"]
    group: Group = "normal"  # normal | failure | edge | heldout
    checks: dict[str, Any] = Field(default_factory=dict)
    # e.g. {"read_only": True, "max_steps": 4, "ordered": True, "judge": True}

    @field_validator("id")
    @classmethod
    def _valid_id(cls, value: str) -> str:
        if not _ID_PATTERN.match(value):
            raise ValueError(f"invalid case id {value!r}: use lowercase letters, digits, _ and -")
        return value

    @field_validator("tags")
    @classmethod
    def _clean_tags(cls, value: list[str]) -> list[str]:
        cleaned = [tag.strip().lower() for tag in value]
        if any(not tag for tag in cleaned):
            raise ValueError("tags must be non-empty strings")
        return cleaned

    def has_check(self, name: str) -> bool:
        return bool(self.checks.get(name, False))

    def limit(self, name: str, default: float) -> float:
        return float(self.checks.get(name, default))


class CaseResult(BaseModel):
    """All runs of one case in one suite execution."""

    id: str
    group: Group
    prompt_version: str
    pass_rate: float
    passed: bool
    runs: list[dict[str, Any]] = Field(default_factory=list)


class SuiteResult(BaseModel):
    prompt_version: str
    repeats: int
    cases: list[CaseResult]
    overall_pass_rate: float
    timestamp: str

    def summary(self) -> dict[str, Any]:
        return {
            "prompt_version": self.prompt_version,
            "repeats": self.repeats,
            "overall_pass_rate": round(self.overall_pass_rate, 4),
            "cases": len(self.cases),
            "passed": sum(1 for c in self.cases if c.passed),
            "timestamp": self.timestamp,
        }


def output_to_dict(output: AgentOutput) -> dict[str, Any]:
    return output.model_dump(mode="json")
