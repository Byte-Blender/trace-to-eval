"""LLM client tests that never touch the network."""

from __future__ import annotations

import time

from agent.llm import OpenAICompatLLM


def test_no_pacing_by_default():
    client = OpenAICompatLLM(model="m", api_key="x", min_interval_s=0)
    started = time.monotonic()
    client._pace()
    client._pace()
    assert time.monotonic() - started < 0.05


def test_pacing_enforces_minimum_interval():
    client = OpenAICompatLLM(model="m", api_key="x", min_interval_s=0.05)
    started = time.monotonic()
    client._pace()
    client._pace()
    assert time.monotonic() - started >= 0.045
