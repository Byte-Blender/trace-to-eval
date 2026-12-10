"""LLM-as-judge grader: binary verdicts, short rubric, cached and calibrated.

Used sparingly, only for fuzzy questions such as "does the natural-language
answer correctly describe the returned rows?".
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from agent.agent import AgentOutput
from agent.llm import BaseLLM, LLMMessage
from evals.graders.deterministic import GradeResult
from evals.schema import EvalCase

CACHE_PATH = Path(__file__).resolve().parent.parent / ".judge_cache.json"

DEFAULT_RUBRIC = (
    "PASS if the answer text accurately describes the returned rows and answers the "
    "user's question. FAIL if it contradicts the rows, invents numbers, or ignores a "
    "detail the question explicitly asked for."
)

JUDGE_SYSTEM = """You are a strict, binary grader. You never give scores out of 10.
Decide PASS or FAIL using only the rubric and the evidence provided.
Respond with JSON only: {"pass": true|false, "reason": "<one short sentence>"}"""


def _extract_json(text: str) -> dict | None:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    match = re.search(r"\{.*\}", candidate, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


class Judge:
    def __init__(self, llm: BaseLLM, cache_path: Path = CACHE_PATH) -> None:
        self.llm = llm
        self.cache_path = cache_path
        self._cache: dict[str, dict] = {}
        if cache_path.exists():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:  # pragma: no cover - corrupt cache
                self._cache = {}

    def _key(self, case: EvalCase, output: AgentOutput, rubric: str) -> str:
        payload = json.dumps(
            {
                "model": self.llm.model,
                "rubric": rubric,
                "question": case.question,
                "answer": output.answer_text,
                "rows": output.rows,
                "sql": output.final_sql,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    def grade(self, case: EvalCase, output: AgentOutput) -> GradeResult:
        rubric = case.checks.get("judge_rubric") or DEFAULT_RUBRIC
        key = self._key(case, output, rubric)
        if key in self._cache:
            cached = self._cache[key]
            return GradeResult("judge", cached["pass"], f"[cached] {cached['reason']}")

        user = json.dumps(
            {
                "question": case.question,
                "sql": output.final_sql,
                "rows": output.rows,
                "answer": output.answer_text,
                "rubric": rubric,
            },
            indent=2,
            default=str,
        )
        response = self.llm.complete(
            [LLMMessage("system", JUDGE_SYSTEM), LLMMessage("user", user)],
            temperature=0.0,
            max_tokens=200,
        )
        parsed = _extract_json(response.text)
        if not parsed or "pass" not in parsed:
            # Fail closed: an unparseable judge is not a pass.
            return GradeResult("judge", False, f"unparseable judge output: {response.text[:120]}")
        verdict = {"pass": bool(parsed["pass"]), "reason": str(parsed.get("reason", ""))[:300]}
        self._cache[key] = verdict
        self._save_cache()
        return GradeResult("judge", verdict["pass"], verdict["reason"])
