"""Unit tests for BFCL-V4 AST grader and Mixed-B compositional grader."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.eval.bfcl_grader import (
    grade_bfcl_single_turn,
    grade_mixed_b_compositional,
    parse_tool_calls,
)


def _make_db(db_path: Path) -> Path:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, city TEXT, amount REAL)")
        conn.executemany(
            "INSERT INTO orders (id, city, amount) VALUES (?, ?, ?)",
            [(1, "Moscow", 50.0), (2, "Kazan", 30.0), (3, "Moscow", 70.0)],
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def test_parse_tool_call_formats() -> None:
    c1 = parse_tool_calls('<tool_call>{"name": "get_weather", "arguments": {"city": "Moscow"}}</tool_call>')
    assert c1 == [{"get_weather": {"city": "Moscow"}}]

    c2 = parse_tool_calls('```json\n{"name": "add", "arguments": {"a": 1, "b": 2}}\n```')
    assert c2 == [{"add": {"a": 1, "b": 2}}]

    c3 = parse_tool_calls('[calculate_area(base=10, height=5)]')
    assert c3 == [{"calculate_area": {"base": 10, "height": 5}}]

    assert parse_tool_calls("Sorry, I cannot help with that using the provided tools.") == []


def test_grade_bfcl_single_turn_ast_and_irrelevance() -> None:
    funcs = [
        {
            "name": "calculate_triangle_area",
            "description": "Calculate triangle area.",
            "parameters": {
                "type": "dict",
                "properties": {
                    "base": {"type": "integer", "description": "Base"},
                    "height": {"type": "integer", "description": "Height"},
                },
                "required": ["base", "height"],
            },
        }
    ]
    pa = [{"calculate_triangle_area": {"base": [10], "height": [5]}}]

    ok = grade_bfcl_single_turn(
        '<tool_call>{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5}}</tool_call>',
        func_descriptions=funcs,
        possible_answer=pa,
        test_category="simple_python",
    )
    assert ok["passed"] == 1

    bad = grade_bfcl_single_turn(
        '<tool_call>{"name": "calculate_triangle_area", "arguments": {"base": 99, "height": 5}}</tool_call>',
        func_descriptions=funcs,
        possible_answer=pa,
        test_category="simple_python",
    )
    assert bad["passed"] == 0

    irr_ok = grade_bfcl_single_turn(
        "No available function matches this request.",
        func_descriptions=funcs,
        possible_answer=None,
        test_category="irrelevance",
    )
    assert irr_ok["passed"] == 1

    irr_bad = grade_bfcl_single_turn(
        '<tool_call>{"name": "calculate_triangle_area", "arguments": {"base": 1, "height": 2}}</tool_call>',
        func_descriptions=funcs,
        possible_answer=None,
        test_category="irrelevance",
    )
    assert irr_bad["passed"] == 0


def test_grade_mixed_b_compositional(tmp_path: Path) -> None:
    db = _make_db(tmp_path / "shop.sqlite")
    gold_sql = "SELECT SUM(amount) FROM orders WHERE city = 'Moscow'"

    # Both AST and SQL succeed
    ok = grade_mixed_b_compositional(
        db_path=db,
        model_output=(
            '<tool_call>{"name": "execute_readonly_sql", '
            '"arguments": {"db_id": "shop", "query": "SELECT SUM(amount) FROM orders WHERE city = \'Moscow\'", '
            '"output_format": "json"}}</tool_call>'
        ),
        expected_db_id="shop",
        gold_sql=gold_sql,
    )
    assert ok["passed"] == 1
    assert ok["ast_passed"] == 1
    assert ok["sql_passed"] == 1

    # Valid AST, wrong SQL
    bad_sql = grade_mixed_b_compositional(
        db_path=db,
        model_output=(
            '<tool_call>{"name": "execute_readonly_sql", '
            '"arguments": {"db_id": "shop", "query": "SELECT COUNT(*) FROM orders", '
            '"output_format": "json"}}</tool_call>'
        ),
        expected_db_id="shop",
        gold_sql=gold_sql,
    )
    assert bad_sql["passed"] == 0
    assert bad_sql["ast_passed"] == 1
    assert bad_sql["sql_passed"] == 0

    # Distractor tool called
    bad_tool = grade_mixed_b_compositional(
        db_path=db,
        model_output='<tool_call>{"name": "list_database_tables", "arguments": {"db_id": "shop"}}</tool_call>',
        expected_db_id="shop",
        gold_sql=gold_sql,
    )
    assert bad_tool["passed"] == 0
    assert bad_tool["ast_passed"] == 0
