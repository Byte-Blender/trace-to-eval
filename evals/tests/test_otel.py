"""Observability tests: redaction and span attributes."""

from __future__ import annotations

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from observability.otel import redact, set_attributes


def test_redact_known_env_secret(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "super-secret-value-123")
    assert "super-secret-value-123" not in redact("key=super-secret-value-123")


def test_redact_patterns():
    assert "sk-abc123def456" not in redact("token sk-abc123def456")
    assert "hunter2" not in redact("password=hunter2")
    assert "[REDACTED]" in redact("Authorization: Bearer abc.def.ghi")


def test_redact_truncates():
    out = redact("x" * 10_000)
    assert len(out) < 10_000
    assert out.endswith("[truncated]")


def test_set_attributes_skips_none_and_redacts(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "topsecret-topsecret")
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")

    with tracer.start_as_current_span("s") as span:
        set_attributes(span, {"a": 1, "b": None, "c": "api topsecret-topsecret", "d": ["topsecret-topsecret"]})

    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["a"] == 1
    assert "b" not in attrs
    assert "topsecret-topsecret" not in attrs["c"]
    assert "topsecret-topsecret" not in str(attrs["d"])


def test_jsonl_exporter_writes_one_physical_line_per_span(tmp_path):
    import json

    from observability.otel import JsonlSpanExporter

    path = tmp_path / "spans.jsonl"
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(path)))
    tracer = provider.get_tracer("test")

    with tracer.start_as_current_span("agent.run") as span:
        span.set_attribute("agent.success", True)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["name"] == "agent.run"
