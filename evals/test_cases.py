"""Live eval suite: one parametrized test per case, repeated N times.

    pytest evals/test_cases.py                 # live runs (needs LLM config)
    EVAL_MODE=replay pytest evals/test_cases.py  # regrade saved outputs, no model calls

A case passes if at least 2 of 3 runs pass (see DEFINITIONS.md).
Results are written to evals/results/runs/<case_id>.json for test_overall.py.
"""

from __future__ import annotations

import os

import pytest

from agent.config import AgentConfig
from evals.runner import (
    load_cases,
    min_passes,
    repeats_from_env,
    replay_case,
    run_case,
    write_case_result,
)

CASES = load_cases()
REPEATS = repeats_from_env()
MODE = os.getenv("EVAL_MODE", "live").lower()


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_case(case) -> None:
    if MODE == "live" and os.getenv("LLM_PROVIDER", "openai").lower() != "mock":
        if not os.getenv("LLM_MODEL"):
            pytest.skip("LLM_MODEL not configured (set it or use LLM_PROVIDER=mock)")

    config = AgentConfig()
    if MODE == "replay":
        result = replay_case(case, config)
        if result is None:
            pytest.skip(f"no saved outputs for {case.id} in prompt {config.prompt_version}")
    else:
        result = run_case(case, config, repeats=REPEATS)

    write_case_result(result)
    needed = min_passes(len(result.runs)) if result.runs else REPEATS
    passes = sum(1 for r in result.runs if r["passed"])
    assert result.passed, (
        f"{case.id}: {passes}/{len(result.runs)} runs passed "
        f"(need {needed}) - pass rate {result.pass_rate:.0%}"
    )
