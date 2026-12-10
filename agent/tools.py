"""SQL execution tool: read-only, guarded, bounded."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

# Statements that must never reach the database.
_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|TRUNCATE)\b",
    re.IGNORECASE,
)
_ALLOWED_START = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
_COMMENT_LINE = re.compile(r"--[^\n]*")
_COMMENT_BLOCK = re.compile(r"/\*.*?\*/", re.DOTALL)


class UnsafeSqlError(ValueError):
    """The generated statement is not a single read-only query."""


class SqlExecutionError(RuntimeError):
    """SQLite rejected the query."""


@dataclass(frozen=True)
class SqlResult:
    sql: str
    columns: list[str]
    rows: list[list]
    row_count: int


def strip_sql_comments(sql: str) -> str:
    return _COMMENT_BLOCK.sub(" ", _COMMENT_LINE.sub(" ", sql)).strip()


def validate_read_only(sql: str) -> str:
    """Return the normalized statement or raise UnsafeSqlError."""
    cleaned = strip_sql_comments(sql)
    if not cleaned:
        raise UnsafeSqlError("empty SQL")
    # Exactly one statement: an optional trailing semicolon only.
    body = cleaned.rstrip().rstrip(";").strip()
    if ";" in body:
        raise UnsafeSqlError("multiple statements are not allowed")
    if not _ALLOWED_START.match(body):
        raise UnsafeSqlError("only SELECT or WITH queries are allowed")
    match = _FORBIDDEN.search(body)
    if match:
        raise UnsafeSqlError(f"forbidden keyword: {match.group(1).upper()}")
    return body


def run_sql(sql: str, db_path: Path, row_limit: int = 200) -> SqlResult:
    """Execute one guarded read-only query and return at most `row_limit` rows."""
    statement = validate_read_only(sql)
    uri = f"file:{Path(db_path).as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:  # pragma: no cover - environment issue
        raise SqlExecutionError(f"cannot open database: {exc}") from exc
    try:
        cursor = conn.execute(statement)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows = [list(r) for r in cursor.fetchmany(row_limit)]
    except sqlite3.Error as exc:
        raise SqlExecutionError(str(exc)) from exc
    finally:
        conn.close()
    return SqlResult(sql=statement, columns=columns, rows=rows, row_count=len(rows))
