"""Binary graders for BFCL-V4 Offline Core (AST + irrelevance) and Mixed-B compositional tasks."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from src.eval.sql_grader import grade_bird_sql

_TOOL_CALL_TAG_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


def _normalize_call_obj(obj: Any) -> dict[str, Any] | None:
    """Normalize common JSON tool-call shapes to {func_name: args_dict}."""
    if not isinstance(obj, dict):
        return None
    if "name" in obj and ("arguments" in obj or "parameters" in obj):
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None
        if isinstance(args, dict):
            return {str(obj["name"]): args}
        return None
    if len(obj) == 1:
        k, v = next(iter(obj.items()))
        if isinstance(v, dict):
            return {str(k): v}
    return None


def _parse_python_call_list(text: str) -> list[dict[str, Any]]:
    """Parse Python-style function calls like [func(a=1, b='x')] via AST."""
    calls: list[dict[str, Any]] = []
    candidate = text.strip()
    if not candidate:
        return calls
    try:
        tree = ast.parse(candidate, mode="eval")
    except SyntaxError:
        return calls

    nodes: list[ast.AST] = []
    if isinstance(tree.body, (ast.List, ast.Tuple)):
        nodes = list(tree.body.elts)
    elif isinstance(tree.body, ast.Call):
        nodes = [tree.body]
    else:
        return calls

    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fname = f"{ast.unparse(node.func.value)}.{node.func.attr}"
        else:
            continue
        args_dict: dict[str, Any] = {}
        ok = True
        for kw in node.keywords:
            if kw.arg is None:
                ok = False
                break
            try:
                args_dict[kw.arg] = ast.literal_eval(kw.value)
            except (ValueError, TypeError):
                ok = False
                break
        if ok:
            calls.append({fname: args_dict})
    return calls


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse model output into a list of {func_name: args_dict} calls.

    Supports <tool_call>...</tool_call>, fenced JSON, raw JSON, and Python call syntax.
    Returns [] if no valid tool call is present (abstention).
    """
    if not text or not text.strip():
        return []
    raw = text.strip()

    # 1. Explicit <tool_call> blocks (Qwen / Hermes format)
    tag_blocks = _TOOL_CALL_TAG_RE.findall(raw)
    if tag_blocks:
        parsed: list[dict[str, Any]] = []
        for blk in tag_blocks:
            blk = blk.strip()
            try:
                obj = json.loads(blk)
                if isinstance(obj, list):
                    for item in obj:
                        norm = _normalize_call_obj(item)
                        if norm is not None:
                            parsed.append(norm)
                else:
                    norm = _normalize_call_obj(obj)
                    if norm is not None:
                        parsed.append(norm)
            except json.JSONDecodeError:
                parsed.extend(_parse_python_call_list(blk))
        return parsed

    # 2. Fenced JSON blocks
    fences = _JSON_FENCE_RE.findall(raw)
    for blk in fences:
        try:
            obj = json.loads(blk.strip())
            if isinstance(obj, list):
                items = [n for x in obj if (n := _normalize_call_obj(x)) is not None]
                if items:
                    return items
            else:
                norm = _normalize_call_obj(obj)
                if norm is not None:
                    return [norm]
        except json.JSONDecodeError:
            continue

    # 3. Direct JSON object or array
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            return [n for x in obj if (n := _normalize_call_obj(x)) is not None]
        norm = _normalize_call_obj(obj)
        if norm is not None:
            return [norm]
    except json.JSONDecodeError:
        pass

    # 4. Python function-call syntax
    py_calls = _parse_python_call_list(raw)
    if py_calls:
        return py_calls

    return []


def grade_bfcl_single_turn(
    model_output: str,
    func_descriptions: list[dict[str, Any]],
    possible_answer: list[dict[str, Any]] | None,
    test_category: str,
    model_name: str = "Qwen/Qwen3.5-4B",
) -> dict[str, Any]:
    """Grade a single-turn BFCL-V4 output using bfcl_eval's official AST checker."""
    calls = parse_tool_calls(model_output)

    # Irrelevance categories expect NO tool call (abstention)
    if "irrelevance" in test_category:
        passed = 1 if len(calls) == 0 else 0
        return {
            "passed": passed,
            "parsed_calls": calls,
            "error": None if passed else "false_positive_tool_call",
        }

    # Relevance categories expect at least one valid call to an offered function
    if test_category == "live_relevance":
        offered = {f.get("name") for f in func_descriptions}
        passed = 1 if (len(calls) > 0 and all(next(iter(c)) in offered for c in calls)) else 0
        return {
            "passed": passed,
            "parsed_calls": calls,
            "error": None if passed else "no_relevant_tool_call",
        }

    if not calls:
        return {"passed": 0, "parsed_calls": [], "error": "no_tool_call_parsed"}

    if possible_answer is None:
        return {"passed": 0, "parsed_calls": calls, "error": "missing_ground_truth"}

    from bfcl_eval.constants.enums import Language
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    if "java" in test_category and "javascript" not in test_category:
        lang = Language.JAVA
    elif "javascript" in test_category:
        lang = Language.JAVASCRIPT
    else:
        lang = Language.PYTHON

    safe_model_name = model_name
    if safe_model_name not in MODEL_CONFIG_MAPPING:
        for fallback in ("Qwen/Qwen3-4B", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct"):
            if fallback in MODEL_CONFIG_MAPPING:
                safe_model_name = fallback
                break
        else:
            safe_model_name = next(iter(MODEL_CONFIG_MAPPING.keys()))

    result = ast_checker(
        func_description=func_descriptions,
        model_output=calls,
        possible_answer=possible_answer,
        language=lang,
        test_category=test_category,
        model_name=safe_model_name,
    )
    valid = bool(result.get("valid", False))
    return {
        "passed": 1 if valid else 0,
        "parsed_calls": calls,
        "error": None if valid else str(result.get("error", "ast_mismatch")),
    }


def grade_mixed_b_compositional(
    db_path: Path,
    model_output: str,
    expected_db_id: str,
    gold_sql: str,
    expected_tool: str = "execute_readonly_sql",
    allowed_formats: tuple[str, ...] = ("json", "csv", "table"),
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Joint binary AST x SQLite EX grader for Mixed-B compositional tasks.

    Passes (1) iff:
      1. Model outputs exactly one tool call to `expected_tool` (no distractors).
      2. Arguments include matching `db_id`, non-empty string `query`, and valid `output_format`.
      3. Read-only SQLite execution of `query` matches `gold_sql`.
    """
    calls = parse_tool_calls(model_output)
    if len(calls) != 1:
        return {
            "passed": 0,
            "ast_passed": 0,
            "sql_passed": 0,
            "parsed_calls": calls,
            "error": f"expected_1_call_got_{len(calls)}",
        }

    fname, args = next(iter(calls[0].items()))
    if fname != expected_tool:
        return {
            "passed": 0,
            "ast_passed": 0,
            "sql_passed": 0,
            "parsed_calls": calls,
            "error": f"wrong_tool:{fname}",
        }

    db_id = args.get("db_id")
    query = args.get("query")
    fmt = args.get("output_format")
    extra_keys = set(args.keys()) - {"db_id", "query", "output_format"}
    if extra_keys:
        return {
            "passed": 0,
            "ast_passed": 0,
            "sql_passed": 0,
            "parsed_calls": calls,
            "error": f"unexpected_args:{sorted(extra_keys)}",
        }
    if db_id != expected_db_id:
        return {
            "passed": 0,
            "ast_passed": 0,
            "sql_passed": 0,
            "parsed_calls": calls,
            "error": f"wrong_db_id:{db_id}",
        }
    if not isinstance(query, str) or not query.strip():
        return {
            "passed": 0,
            "ast_passed": 0,
            "sql_passed": 0,
            "parsed_calls": calls,
            "error": "missing_or_invalid_query",
        }
    if not isinstance(fmt, str) or fmt.lower() not in allowed_formats:
        return {
            "passed": 0,
            "ast_passed": 0,
            "sql_passed": 0,
            "parsed_calls": calls,
            "error": f"invalid_output_format:{fmt}",
        }

    sql_res = grade_bird_sql(db_path=db_path, pred_text=query, gold_sql=gold_sql, timeout_s=timeout_s)
    sql_passed = int(sql_res["passed"])
    return {
        "passed": 1 if sql_passed == 1 else 0,
        "ast_passed": 1,
        "sql_passed": sql_passed,
        "parsed_calls": calls,
        "pred_sql": sql_res.get("pred_sql", ""),
        "error": sql_res.get("error"),
    }
