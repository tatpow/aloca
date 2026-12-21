"""Read-only SQLite execution accuracy (EX) grader for BIRD-SQL (100% native Windows)."""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

_SQL_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_SQL_TAG_RE = re.compile(r"<sql>\s*(.*?)\s*</sql>", re.IGNORECASE | re.DOTALL)


def extract_sql(text: str) -> str:
    """Extract a clean SQL statement from raw model output."""
    if not text:
        return ""
    cleaned = text.strip()

    tag_match = _SQL_TAG_RE.search(cleaned)
    if tag_match:
        return tag_match.group(1).strip().rstrip(";").strip()

    fence_matches = _SQL_FENCE_RE.findall(cleaned)
    if fence_matches:
        return fence_matches[-1].strip().rstrip(";").strip()

    # Fallback: locate the first SELECT / WITH statement if extra prose precedes it
    stmt_match = re.search(r"\b(WITH|SELECT)\b.*", cleaned, re.IGNORECASE | re.DOTALL)
    if stmt_match:
        sql = stmt_match.group(0).strip()
        if ";" in sql:
            sql = sql.split(";", 1)[0]
        return sql.strip()

    return cleaned.rstrip(";").strip()


def _normalize_value(val: Any) -> Any:
    """Normalize numeric/bytes values slightly for stable multiset row comparison."""
    if isinstance(val, bytes):
        return val.hex()
    if isinstance(val, float):
        return round(val, 6)
    return val


def execute_sqlite_readonly(
    db_path: Path, sql: str, timeout_s: float = 10.0
) -> tuple[Counter[tuple[Any, ...]] | None, str | None]:
    """Execute SQL strictly read-only with a progress-handler timeout.

    Returns (row_multiset, None) on success, or (None, error_message) on failure.
    """
    if not sql or not sql.strip():
        return None, "empty_sql"
    db_file = Path(db_path).resolve()
    if not db_file.exists():
        return None, f"db_not_found:{db_file}"

    uri = f"file:{db_file.as_posix()}?mode=ro"
    deadline = time.perf_counter() + timeout_s
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_s)
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")

        def _progress_handler() -> int:
            return 1 if time.perf_counter() > deadline else 0

        conn.set_progress_handler(_progress_handler, 10000)
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        normalized = Counter(tuple(_normalize_value(c) for c in row) for row in rows)
        return normalized, None
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        if "interrupted" in msg.lower():
            return None, "timeout"
        return None, f"sqlite_operational_error:{msg}"
    except sqlite3.Error as exc:
        return None, f"sqlite_error:{exc}"
    finally:
        if conn is not None:
            conn.close()


def grade_bird_sql(
    db_path: Path,
    pred_text: str,
    gold_sql: str,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Grade predicted SQL against gold SQL via binary read-only SQLite EX (0 or 1)."""
    pred_sql = extract_sql(pred_text)
    if not pred_sql:
        return {"passed": 0, "pred_sql": "", "error": "empty_sql"}

    gold_rows, gold_err = execute_sqlite_readonly(db_path, gold_sql, timeout_s=timeout_s)
    if gold_err is not None:
        return {"passed": 0, "pred_sql": pred_sql, "error": f"gold_{gold_err}"}

    pred_rows, pred_err = execute_sqlite_readonly(db_path, pred_sql, timeout_s=timeout_s)
    if pred_err is not None:
        return {"passed": 0, "pred_sql": pred_sql, "error": pred_err}

    passed = 1 if pred_rows == gold_rows else 0
    return {
        "passed": passed,
        "pred_sql": pred_sql,
        "error": None if passed else "result_mismatch",
    }
