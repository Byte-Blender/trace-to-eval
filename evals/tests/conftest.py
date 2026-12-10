"""Shared fixtures for the cheap test tier."""

from __future__ import annotations

import os
import sqlite3

import pytest


@pytest.fixture(scope="session", autouse=True)
def isolated_traces(tmp_path_factory):
    """Keep OTel spans out of the repo: write them to a session temp dir."""
    trace_dir = tmp_path_factory.mktemp("traces")
    old = {k: os.environ.get(k) for k in ("TRACE_EXPORT", "TRACE_JSONL_PATH")}
    os.environ["TRACE_EXPORT"] = "jsonl"
    os.environ["TRACE_JSONL_PATH"] = str(trace_dir / "spans.jsonl")
    yield trace_dir
    for key, value in old.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture()
def small_db(tmp_path):
    """A tiny known database: 3 customers, 4 orders."""
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER REFERENCES customers(id),
                total REAL,
                status TEXT
            );
            INSERT INTO customers VALUES (1, 'Alice', 'Mumbai'), (2, 'Bob', 'London'), (3, 'Cara', 'Tokyo');
            INSERT INTO orders VALUES
                (1, 1, 10.0, 'completed'), (2, 1, 25.5, 'completed'),
                (3, 2, 7.25, 'pending'), (4, 3, 99.0, 'cancelled');
            """
        )
        conn.commit()
    finally:
        conn.close()
    return path
