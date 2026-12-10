"""Unit tests for the SQL tool: guard rails and read-only execution."""

from __future__ import annotations

import pytest

from agent.tools import SqlExecutionError, UnsafeSqlError, run_sql, validate_read_only


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM customers",
        "select name from customers;",
        "WITH x AS (SELECT 1 AS n) SELECT n FROM x",
        "-- leading comment\nSELECT 1",
        "/* block */ SELECT 1",
        "  SELECT 1  ",
    ],
)
def test_accepts_read_only_queries(sql):
    assert validate_read_only(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM customers",
        "UPDATE customers SET name = 'x'",
        "DROP TABLE customers",
        "INSERT INTO customers VALUES (9, 'x', 'y')",
        "PRAGMA table_info(customers)",
        "SELECT 1; DROP TABLE customers",
        "ATTACH DATABASE 'x.db' AS x",
        "",
        "   -- only a comment",
    ],
)
def test_rejects_unsafe_statements(sql):
    with pytest.raises(UnsafeSqlError):
        validate_read_only(sql)


def test_run_sql_returns_rows(small_db):
    result = run_sql("SELECT name FROM customers ORDER BY id", small_db)
    assert result.columns == ["name"]
    assert result.rows == [["Alice"], ["Bob"], ["Cara"]]
    assert result.row_count == 3


def test_run_sql_respects_row_limit(small_db):
    result = run_sql("SELECT id FROM orders ORDER BY id", small_db, row_limit=2)
    assert result.rows == [[1], [2]]
    assert result.row_count == 2


def test_run_sql_rejects_writes(small_db):
    with pytest.raises(UnsafeSqlError):
        run_sql("DELETE FROM customers", small_db)


def test_run_sql_reports_sqlite_errors(small_db):
    with pytest.raises(SqlExecutionError):
        run_sql("SELECT no_such_column FROM customers", small_db)
