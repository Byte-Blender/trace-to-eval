"""Export failed agent runs as draft eval cases.

Sources:
  --from-jsonl traces/spans.jsonl       local OTel JSONL span dump
  --trace-id <id> --langfuse            fetch one trace from Langfuse

Drafts land in evals/cases/drafts/ (the suite only loads evals/cases/*.jsonl),
so they never enter the gate until you fill in the expected result and move
them into failures.jsonl. Use promote_trace.py for that step.

Usage:
  python scripts/export_failures.py --from-jsonl traces/spans.jsonl
  python scripts/export_failures.py --trace-id abc123 --langfuse
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DRAFTS_DIR = ROOT_DIR / "evals" / "cases" / "drafts"
FAILURES_PATH = ROOT_DIR / "evals" / "cases" / "failures.jsonl"


# ------------------------------------------------------------------ helpers


def _slug(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len].rstrip("_") or "case"


def infer_tags(error: str | None) -> list[str]:
    """Map an error message to the failure tags from DEFINITIONS.md."""
    err = (error or "").lower()
    if "no such column" in err or "no such table" in err:
        return ["hallucinated_column"]
    if "syntax error" in err:
        return ["syntax_error"]
    if "multiple statements" in err or "forbidden keyword" in err or "read-only" in err:
        return ["unsafe_statement"]
    if "step budget" in err:
        return ["looped_too_long"]
    if "no sql" in err:
        return ["ignored_question_detail"]
    return ["needs_review"]


def _existing_source_ids() -> set[str]:
    ids: set[str] = set()
    for path in (FAILURES_PATH, *DRAFTS_DIR.glob("*.jsonl")):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                ids.add(json.loads(line).get("source_trace_id") or "")
            except json.JSONDecodeError:
                continue
    return ids


def draft_from_span_attrs(trace_id: str, attrs: dict[str, Any]) -> dict:
    question = attrs.get("agent.question") or "(question not recorded)"
    error = attrs.get("agent.error")
    short_id = trace_id.removeprefix("0x")[-8:]
    return {
        "id": f"draft_{_slug(question)}_{short_id}",
        "source_trace_id": trace_id.removeprefix("0x"),
        "question": question,
        "expected_sql": None,
        "expected_rows": None,
        "tags": infer_tags(error),
        "group": "failure",
        "checks": {"max_steps": 4},
    }


def failed_runs_from_jsonl(path: Path) -> list[dict]:
    """One draft per failed agent.run span in a local span dump."""
    drafts: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            span = json.loads(line)
        except json.JSONDecodeError:
            continue
        if span.get("name") != "agent.run":
            continue
        attrs = span.get("attributes") or {}
        if attrs.get("agent.success", True) and not attrs.get("agent.error"):
            continue
        trace_id = (span.get("context") or {}).get("trace_id", "")
        drafts[trace_id] = draft_from_span_attrs(trace_id, attrs)
    return list(drafts.values())


def fetch_langfuse_trace(trace_id: str) -> dict:
    host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/")
    public = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret = os.getenv("LANGFUSE_SECRET_KEY")
    if not (public and secret):
        raise RuntimeError("LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY must be set")
    auth = base64.b64encode(f"{public}:{secret}".encode()).decode()
    request = urllib.request.Request(
        f"{host}/api/public/traces/{trace_id}",
        headers={"Authorization": f"Basic {auth}"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - trusted host
        return json.loads(response.read().decode())


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("question", "query", "input", "prompt"):
            if key in value:
                return _as_text(value[key])
    return json.dumps(value, default=str)[:500]


def draft_from_langfuse_trace(trace: dict) -> dict:
    trace_id = trace.get("id", "")
    question = _as_text(trace.get("input")) or "(question not recorded)"
    output = _as_text(trace.get("output")) or ""
    short_id = trace_id[-8:]
    return {
        "id": f"draft_{_slug(question)}_{short_id}",
        "source_trace_id": trace_id,
        "question": question,
        "expected_sql": None,
        "expected_rows": None,
        "tags": infer_tags(output),
        "group": "failure",
        "checks": {"max_steps": 4},
    }


def write_drafts(drafts: list[dict], out: Path) -> Path:
    existing = _existing_source_ids()
    fresh = [d for d in drafts if d["source_trace_id"] not in existing]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        for draft in fresh:
            fh.write(json.dumps(draft) + "\n")
    return out


# ------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-jsonl", type=Path, help="local OTel span dump")
    source.add_argument("--trace-id", help="Langfuse trace id")
    parser.add_argument("--langfuse", action="store_true", help="with --trace-id: fetch from Langfuse")
    parser.add_argument("--out", type=Path, default=DRAFTS_DIR / "drafts.jsonl")
    args = parser.parse_args(argv)

    if args.from_jsonl:
        if not args.from_jsonl.exists():
            parser.error(f"{args.from_jsonl} does not exist")
        drafts = failed_runs_from_jsonl(args.from_jsonl)
    else:
        if not args.langfuse:
            parser.error("--trace-id requires --langfuse")
        drafts = [draft_from_langfuse_trace(fetch_langfuse_trace(args.trace_id))]

    if not drafts:
        print("No failed runs found.")
        return 0
    out = write_drafts(drafts, args.out)
    print(f"Wrote {len(drafts)} draft(s) to {out}. Fill in expected rows, then promote them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
