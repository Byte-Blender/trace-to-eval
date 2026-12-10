"""Promote one failed trace into a regression case, closing the loop.

    failure in a trace -> draft case -> expected result -> failures.jsonl -> red test

Usage:
  python scripts/promote_trace.py <trace_id> --langfuse
  python scripts/promote_trace.py <trace_id> --from-jsonl traces/spans.jsonl

Prompts for the reference SQL (or expected rows), verifies it against the
sample database, and appends a validated EvalCase to failures.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.config import DEFAULT_DB_PATH
from agent.tools import SqlExecutionError, UnsafeSqlError, run_sql
from evals.schema import EvalCase
from scripts.export_failures import (
    _parse_span,
    _slug,
    draft_from_langfuse_trace,
    draft_from_span_attrs,
    fetch_langfuse_trace,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
FAILURES_PATH = ROOT_DIR / "evals" / "cases" / "failures.jsonl"


def _normalize_trace_id(trace_id: str) -> str:
    return trace_id.strip().removeprefix("0x").lower()


def find_draft_in_jsonl(path: Path, trace_id: str) -> dict | None:
    wanted = _normalize_trace_id(trace_id)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        span = _parse_span(line)
        if span is None or span.get("name") != "agent.run":
            continue
        span_trace = _normalize_trace_id((span.get("context") or {}).get("trace_id", ""))
        if span_trace == wanted or span_trace.endswith(wanted) or wanted.endswith(span_trace):
            return draft_from_span_attrs(span_trace, span.get("attributes") or {})
    return None


def already_promoted(trace_id: str) -> bool:
    if not FAILURES_PATH.exists():
        return False
    wanted = _normalize_trace_id(trace_id)
    for line in FAILURES_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            source = _normalize_trace_id(json.loads(line).get("source_trace_id") or "")
        except json.JSONDecodeError:
            continue
        if source and (source == wanted or source.endswith(wanted) or wanted.endswith(source)):
            return True
    return False


def prompt_expected_result() -> tuple[str | None, list | None]:
    sql = input("Reference SQL (blank to enter expected rows manually): ").strip()
    if not sql:
        raw = input("Expected rows as JSON (e.g. [[3]]): ").strip()
        return None, json.loads(raw or "[]")
    try:
        result = run_sql(sql, DEFAULT_DB_PATH)
    except (UnsafeSqlError, SqlExecutionError) as exc:
        print(f"Reference SQL failed: {exc}")
        return None, None
    print(f"{result.row_count} row(s): {result.rows[:5]!r}")
    if input("Save this as the expected result? [y/N] ").strip().lower() != "y":
        return None, None
    return result.sql, result.rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_id")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--langfuse", action="store_true")
    source.add_argument("--from-jsonl", type=Path)
    parser.add_argument("--file", type=Path, default=FAILURES_PATH)
    parser.add_argument("--expected-sql", default=None, help="reference SQL (skips the prompt)")
    parser.add_argument("--tags", nargs="*", default=None, help="override inferred failure tags")
    parser.add_argument("--yes", action="store_true", help="accept the computed expected rows")
    args = parser.parse_args(argv)

    if already_promoted(args.trace_id):
        print(f"Trace {args.trace_id} is already in {args.file}.")
        return 1

    if args.from_jsonl:
        draft = find_draft_in_jsonl(args.from_jsonl, args.trace_id)
        if draft is None:
            print(f"Trace {args.trace_id} not found in {args.from_jsonl}.")
            return 1
    else:
        draft = draft_from_langfuse_trace(fetch_langfuse_trace(args.trace_id))

    print(f"\nQuestion: {draft['question']}")
    print(f"Tags:     {draft['tags']}")

    if args.expected_sql:
        try:
            result = run_sql(args.expected_sql, DEFAULT_DB_PATH)
        except (UnsafeSqlError, SqlExecutionError) as exc:
            print(f"Reference SQL failed: {exc}")
            return 1
        print(f"{result.row_count} row(s): {result.rows[:5]!r}")
        if not args.yes and input("Save this as the expected result? [y/N] ").strip().lower() != "y":
            print("Nothing saved.")
            return 1
        expected_sql, expected_rows = result.sql, result.rows
    else:
        expected_sql, expected_rows = prompt_expected_result()
    if expected_rows is None:
        print("Nothing saved.")
        return 1

    tags = args.tags if args.tags is not None else draft["tags"]
    case = EvalCase(
        id=f"failure_{_slug(draft['question'])}_{draft['source_trace_id'][-8:]}",
        source_trace_id=draft["source_trace_id"],
        question=draft["question"],
        expected_sql=expected_sql,
        expected_rows=expected_rows,
        tags=tags,
        group="failure",
        checks={"max_steps": 4},
    )

    args.file.parent.mkdir(parents=True, exist_ok=True)
    with args.file.open("a", encoding="utf-8") as fh:
        fh.write(case.model_dump_json() + "\n")
    print(f"Added {case.id} to {args.file}. The test should now fail until the agent is fixed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
