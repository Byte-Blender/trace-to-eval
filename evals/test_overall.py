"""Aggregate gate: the suite must not regress more than 5 points below baseline.

Run after test_cases.py (same session):

    pytest evals/test_cases.py
    pytest evals/test_overall.py

Override the tolerance with GATE_THRESHOLD_PP (percentage points).
"""

from __future__ import annotations

import os

import pytest

from evals.runner import RESULTS_DIR, load_baseline, overall_pass_rate, read_case_results

THRESHOLD_PP = float(os.getenv("GATE_THRESHOLD_PP", "5"))


def test_overall_pass_rate() -> None:
    results = read_case_results()
    if not results:
        pytest.skip(f"no case results found in {RESULTS_DIR / 'runs'}; run test_cases.py first")

    baseline = load_baseline()
    if not baseline or baseline.get("overall_pass_rate") is None:
        pytest.skip("no baseline recorded; run `python -m evals.runner --save-baseline`")

    rate = overall_pass_rate(results)
    required = baseline["overall_pass_rate"] - THRESHOLD_PP / 100
    assert rate >= required, (
        f"overall pass rate {rate:.1%} is below baseline {baseline['overall_pass_rate']:.1%} "
        f"minus {THRESHOLD_PP:g}pp (gate: {required:.1%}) - prompt {baseline.get('prompt_version')}"
    )
