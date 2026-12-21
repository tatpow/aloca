"""Unit tests for the read-only SQLite execution accuracy grader."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.eval.sql_grader import execute_sqlite_readonly, extract_sql, grade_bird_sql


def _make_sample_db(db_path: Path) -> Path:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, spend REAL)")
        conn.executemany(
            "INSERT INTO users (id, name, spend) VALUES (?, ?, ?)",
            [(1, "Alice", 120.5), (2, "Bob", 80.0), (3, "Carol", 120.5)],
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def test_extract_sql_variants() -> None:
    assert extract_sql("```sql\nSELECT * FROM users;\n```") == "SELECT * FROM users"
    assert extract_sql("<sql>SELECT id FROM users</sql>") == "SELECT id FROM users"
    assert extract_sql("Here is the query: SELECT name FROM users;") == "SELECT name FROM users"
    assert extract_sql("") == ""


def test_grade_bird_sql_correct_and_wrong(tmp_path: Path) -> None:
    db = _make_sample_db(tmp_path / "test.sqlite")
    gold = "SELECT name FROM users WHERE spend >= 100 ORDER BY name"

    # Correct regardless of row order (multiset comparison)
    ok = grade_bird_sql(db, "```sql\nSELECT name FROM users WHERE spend > 100;\n```", gold)
    assert ok["passed"] == 1
    assert ok["error"] is None

    # Wrong result
    bad = grade_bird_sql(db, "SELECT name FROM users WHERE spend < 100", gold)
    assert bad["passed"] == 0
    assert bad["error"] == "result_mismatch"

    # Syntax error
    syn = grade_bird_sql(db, "SELECT FROM WHERE", gold)
    assert syn["passed"] == 0
    assert "sqlite" in str(syn["error"])


def test_readonly_blocks_mutations(tmp_path: Path) -> None:
    db = _make_sample_db(tmp_path / "ro.sqlite")
    rows, err = execute_sqlite_readonly(db, "DROP TABLE users")
    assert rows is None
    assert err is not None


def test_timeout_interrupts_expensive_query(tmp_path: Path) -> None:
    db = _make_sample_db(tmp_path / "slow.sqlite")
    # Recursive CTE generating huge number of steps
    sql = (
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 50000000) "
        "SELECT SUM(x) FROM cnt"
    )
    rows, err = execute_sqlite_readonly(db, sql, timeout_s=0.1)
    assert rows is None
    assert err == "timeout"
