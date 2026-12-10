"""LLM client abstraction.

One provider-agnostic interface (`BaseLLM`), an OpenAI-compatible
implementation (works with Groq, OpenRouter, Gemini-compatible endpoints,
Ollama, ...), and a deterministic mock for offline tests and replay.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import openai


@dataclass(frozen=True)
class LLMMessage:
    role: str  # system | user | assistant
    content: str


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


class BaseLLM(Protocol):
    model: str

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse: ...


class OpenAICompatLLM:
    """Any endpoint that speaks the OpenAI chat-completions API."""

    # Shared across instances (agent + judge) so the combined request rate
    # stays under a free-tier requests-per-minute limit.
    _pace_lock = threading.Lock()
    _last_request = 0.0

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 5,
        min_interval_s: float | None = None,
    ) -> None:
        self.model = model
        self._min_interval = (
            float(os.getenv("LLM_MIN_INTERVAL_S", "0")) if min_interval_s is None else min_interval_s
        )
        self._client = openai.OpenAI(
            base_url=base_url or os.getenv("LLM_BASE_URL") or None,
            api_key=api_key or os.getenv("LLM_API_KEY") or "not-needed",
            timeout=timeout_s,
            max_retries=max_retries,  # handles free-tier rate limits with backoff
        )

    def _pace(self) -> None:
        """Enforce a minimum gap between requests (e.g. 15 RPM -> 4.5s)."""
        if self._min_interval <= 0:
            return
        with OpenAICompatLLM._pace_lock:
            wait = self._min_interval - (time.monotonic() - OpenAICompatLLM._last_request)
            if wait > 0:
                time.sleep(wait)
            OpenAICompatLLM._last_request = time.monotonic()

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        self._pace()
        started = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency = time.perf_counter() - started
        usage = resp.usage
        return LLMResponse(
            text=(resp.choices[0].message.content or "").strip(),
            model=self.model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=latency,
        )


@dataclass
class MockLLM:
    """Deterministic stand-in.

    Pass a list of responses to replay a scripted conversation, or a callable
    that maps the latest user message to a reply.
    """

    model: str = "mock"
    responses: list[str] = field(default_factory=list)
    handler: Callable[[Sequence[LLMMessage]], str] | None = None
    calls: list[list[LLMMessage]] = field(default_factory=list)

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if self.handler is not None:
            text = self.handler(messages)
        elif self.responses:
            text = self.responses.pop(0)
        else:
            text = "SELECT 1 AS answer"
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=sum(len(m.content.split()) for m in messages),
            output_tokens=len(text.split()),
            latency_s=0.0,
        )


def get_llm(model: str | None = None) -> BaseLLM:
    """Build the LLM from environment configuration."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "mock":
        return MockLLM()
    model = model or os.getenv("LLM_MODEL")
    if not model:
        raise RuntimeError(
            "LLM_MODEL is not set. Copy .env.example to .env and configure your provider, "
            "or set LLM_PROVIDER=mock for offline runs."
        )
    return OpenAICompatLLM(model)
