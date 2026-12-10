"""OpenTelemetry setup.

Exports spans to:
  * Langfuse via OTLP/HTTP when LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY are set,
  * a local JSONL file (default) so traces are inspectable without any backend,
  * the console when TRACE_EXPORT=console.

Secrets are redacted before they can reach a span attribute.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    ReadableSpan,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Span, Status, StatusCode

from agent.config import ROOT_DIR

SERVICE_NAME = "trace-to-eval"

# Patterns that look like credentials, plus exact values from the environment.
_SECRET_PATTERNS = [
    re.compile(r"(?:sk-[A-Za-z0-9_\-]{8,})"),
    re.compile(r"(?:gsk_[A-Za-z0-9_\-]{8,})"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE),
    re.compile(r"((?:api[_-]?key|secret|password|token)\s*[=:]\s*)\S+", re.IGNORECASE),
]


def _known_secrets() -> list[str]:
    values = []
    for key in ("LLM_API_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY"):
        value = os.getenv(key)
        if value and len(value) >= 6:
            values.append(value)
    return values


def redact(text: str, max_len: int = 4000) -> str:
    """Mask credential-looking substrings and truncate very long payloads."""
    if not text:
        return text
    out = text
    for secret in _known_secrets():
        out = out.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub(lambda m: (m.group(1) if m.lastindex else "") + "[REDACTED]", out)
    if len(out) > max_len:
        out = out[:max_len] + "...[truncated]"
    return out


def set_attributes(span: Span, attributes: Mapping[str, Any]) -> None:
    """Set span attributes, skipping None values and redacting strings."""
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, str):
            value = redact(value)
        elif isinstance(value, (list, tuple)):
            value = [redact(v) if isinstance(v, str) else v for v in value]
        span.set_attribute(key, value)


def mark_error(span: Span, exc: BaseException) -> None:
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, redact(str(exc))))


class JsonlSpanExporter(SpanExporter):
    """Append finished spans as JSON lines to a local file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: list[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                for span in spans:
                    payload = span.to_json(indent=None)  # one physical line per span
                    if not isinstance(payload, str):  # older/newer SDKs may return a dict
                        payload = json.dumps(payload, default=str)
                    fh.write(payload + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


def _langfuse_otlp_exporter() -> OTLPSpanExporter | None:
    public = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret = os.getenv("LANGFUSE_SECRET_KEY")
    if not (public and secret):
        return None
    # LANGFUSE_BASE_URL is the name Langfuse's own docs/env use; LANGFUSE_HOST kept as alias.
    # EU: https://cloud.langfuse.com   US: https://us.cloud.langfuse.com
    host = (
        os.getenv("LANGFUSE_BASE_URL")
        or os.getenv("LANGFUSE_HOST")
        or "https://cloud.langfuse.com"
    ).rstrip("/")
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or f"{host}/api/public/otel"
    endpoint = endpoint.rstrip("/")
    if not endpoint.endswith("/v1/traces"):
        endpoint += "/v1/traces"
    headers = os.getenv("OTEL_EXPORTER_OTLP_HEADERS")
    if not headers:
        auth = base64.b64encode(f"{public}:{secret}".encode()).decode()
        headers = f"Authorization=Basic {auth}"
    return OTLPSpanExporter(endpoint=endpoint, headers=dict(
        item.split("=", 1) for item in headers.split(",") if "=" in item
    ))


_configured = False


def setup_tracing(service_name: str = SERVICE_NAME) -> None:
    """Configure the global tracer provider once per process."""
    global _configured
    if _configured:
        return

    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": service_name,
                "service.version": "0.1.0",
                "deployment.environment": "local",
            }
        )
    )

    exporters: list[SpanExporter] = []
    otlp = _langfuse_otlp_exporter()
    if otlp is not None:
        exporters.append(otlp)

    export_mode = os.getenv("TRACE_EXPORT", "jsonl").lower()
    if export_mode == "console":
        exporters.append(ConsoleSpanExporter())
    if export_mode in ("jsonl", "otlp"):
        path = Path(os.getenv("TRACE_JSONL_PATH", str(ROOT_DIR / "traces" / "spans.jsonl")))
        if not path.is_absolute():
            path = ROOT_DIR / path
        exporters.append(JsonlSpanExporter(path))

    if not exporters:
        exporters.append(ConsoleSpanExporter())

    for exporter in exporters:
        # Simple processor: short-lived CLI/test runs must not lose spans on exit.
        provider.add_span_processor(SimpleSpanProcessor(exporter))

    trace.set_tracer_provider(provider)
    _configured = True


def get_tracer() -> trace.Tracer:
    setup_tracing()
    return trace.get_tracer(SERVICE_NAME)
