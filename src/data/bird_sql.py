"""Download and prepare group-disjoint BIRD-SQL splits with rich official schemas."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download

from src.data.schemas import AlocaSample, write_jsonl
from src.eval.sql_grader import execute_sqlite_readonly

RAW_DIR = Path("data/raw/bird")
OUT_DIR = Path("data/processed/bird_sql")

# 11 diverse, compact BIRD-train DBs (~50 MB total) reserved strictly for D_route
# so Stage 1B can collect real SQLite execution utilities u_k(x).
ROUTE_DB_IDS: tuple[str, ...] = (
    "books",
    "cars",
    "citeseer",
    "cookbook",
    "disney",
    "food_inspection",
    "genes",
    "movie_3",
    "professional_basketball",
    "regional_sales",
    "superstore",
)

EXCLUDED_DB_IDS: tuple[str, ...] = ("works_cycles",)

SQL_SYSTEM_PROMPT = (
    "You are a precise SQLite expert. Given a database schema, optional evidence, and a question, "
    "output ONLY a single valid SQLite query inside a ```sql ... ``` block."
)


def _format_example_val(val: Any, max_len: int = 40) -> str:
    if isinstance(val, str):
        s = val.replace("\n", " ").strip()
        if len(s) > max_len:
            s = s[: max_len - 3] + "..."
        return repr(s)
    return repr(val)


def _build_rich_route_schema(
    db_path: Path,
    db_id: str,
    col_meanings: dict[str, str],
    max_tables: int = 40,
    max_cols_per_table: int = 40,
) -> str:
    """Build rich CREATE TABLE schema with column meanings and up to 3 read-only example values."""
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name LIMIT ?",
                (max_tables,),
            ).fetchall()
        ]
        blocks: list[str] = []
        for tbl in tables:
            safe_tbl = tbl.replace('"', '""')
            col_info = conn.execute(f'PRAGMA table_info("{safe_tbl}")').fetchall()
            lines = [f"CREATE TABLE `{tbl}` ("]
            pks: list[str] = []
            for cid, col_name, col_type, notnull, dflt_val, pk in col_info[:max_cols_per_table]:
                if pk:
                    pks.append(f"`{col_name}`")
                ctype = (col_type or "TEXT").upper()
                meaning = col_meanings.get(f"{db_id}|{tbl}|{col_name}", "").strip()
                if len(meaning) > 120:
                    meaning = meaning[:117] + "..."
                examples: list[str] = []
                try:
                    safe_col = col_name.replace('"', '""')
                    ex_rows = conn.execute(
                        f'SELECT DISTINCT "{safe_col}" FROM "{safe_tbl}" '
                        f'WHERE "{safe_col}" IS NOT NULL LIMIT 3'
                    ).fetchall()
                    examples = [_format_example_val(r[0]) for r in ex_rows]
                except sqlite3.Error:
                    pass
                comment_parts: list[str] = []
                if meaning:
                    comment_parts.append(meaning)
                if examples:
                    comment_parts.append(f"example: [{', '.join(examples)}]")
                comment = f" -- {'; '.join(comment_parts)}" if comment_parts else ""
                lines.append(f"    `{col_name}` {ctype},{comment}")
            if pks:
                lines.append(f"    PRIMARY KEY ({', '.join(pks)})")
            else:
                lines[-1] = lines[-1].replace(",", "", 1) if "," in lines[-1] else lines[-1]
            lines.append(");")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)
    finally:
        conn.close()


def _build_train_schema_map(col_meanings: dict[str, str]) -> dict[str, str]:
    """Build lightweight table/column schemas from train_column_meaning.json for train DBs."""
    grouped: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for key, meaning in col_meanings.items():
        parts = key.split("|", 2)
        if len(parts) != 3:
            continue
        db_id, tbl, col = parts
        m = str(meaning or "").replace("\n", " ").strip()
        if len(m) > 100:
            m = m[:97] + "..."
        grouped[db_id][tbl].append((col, m))

    out: dict[str, str] = {}
    for db_id, tables in grouped.items():
        blocks: list[str] = []
        for tbl in sorted(tables.keys()):
            lines = [f"CREATE TABLE `{tbl}` ("]
            for col, m in tables[tbl]:
                comment = f" -- {m}" if m else ""
                lines.append(f"    `{col}`,{comment}")
            lines.append(");")
            blocks.append("\n".join(lines))
        out[db_id] = "\n\n".join(blocks)
    return out


def _format_sql_prompt(db_id: str, question: str, evidence: str = "", schema: str = "") -> str:
    parts = [f"Database ID: {db_id}"]
    if schema:
        parts.append(f"Schema:\n{schema}")
    if evidence and evidence.strip():
        parts.append(f"Hint / Evidence: {evidence.strip()}")
    parts.append(f"Question: {question.strip()}")
    parts.append("Write the SQLite query:")
    return "\n\n".join(parts)


def download_bird_assets() -> dict[str, Path]:
    """Download filtered train JSONL, column meanings, Mini-Dev 2026 SQLite, dev DBs, and 11 route DBs."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    train_jsonl = Path(
        hf_hub_download(
            repo_id="birdsql/bird23-train-filtered",
            filename="data/train-00000-of-00001.jsonl",
            repo_type="dataset",
            local_dir=str(RAW_DIR / "bird23_train_filtered"),
        )
    )
    train_col_meanings = Path(
        hf_hub_download(
            repo_id="birdsql/bird23-train-filtered",
            filename="train_column_meaning.json",
            repo_type="dataset",
            local_dir=str(RAW_DIR / "bird23_train_filtered"),
        )
    )
    mini_dev_jsonl = Path(
        hf_hub_download(
            repo_id="birdsql/bird_mini_dev",
            filename="data/mini_dev_sqlite.jsonl",
            repo_type="dataset",
            local_dir=str(RAW_DIR / "bird_mini_dev"),
        )
    )
    mini_dev_schemas = Path(
        hf_hub_download(
            repo_id="birdsql/bird_mini_dev",
            filename="baseline_inference/schemas/sqlite.json",
            repo_type="dataset",
            local_dir=str(RAW_DIR / "bird_mini_dev"),
        )
    )

    birdbench_dir = Path(
        snapshot_download(
            repo_id="premai-io/birdbench",
            repo_type="dataset",
            local_dir=str(RAW_DIR / "birdbench"),
            allow_patterns=[
                "validation/validation.json",
                "validation/dev_databases/*/*.sqlite",
            ],
        )
    )

    route_patterns = [
        f"train/train_databases/{db_id}/{db_id}.sqlite" for db_id in ROUTE_DB_IDS
    ]
    snapshot_download(
        repo_id="premai-io/birdbench",
        repo_type="dataset",
        local_dir=str(RAW_DIR / "birdbench"),
        allow_patterns=route_patterns,
    )

    return {
        "train_jsonl": train_jsonl,
        "train_col_meanings": train_col_meanings,
        "mini_dev_jsonl": mini_dev_jsonl,
        "mini_dev_schemas": mini_dev_schemas,
        "validation_json": birdbench_dir / "validation" / "validation.json",
        "dev_db_root": birdbench_dir / "validation" / "dev_databases",
        "route_db_root": birdbench_dir / "train" / "train_databases",
    }


def _check_gold_execution(samples: list[AlocaSample], max_check: int = 100) -> dict[str, Any]:
    """Sanity-check gold SQL execution rate on a deterministic subset of samples."""
    subset = samples[:max_check]
    ok = 0
    errors: dict[str, int] = defaultdict(int)
    for s in subset:
        db_path = Path(s.metadata["db_path"])
        rows, err = execute_sqlite_readonly(db_path, s.reference, timeout_s=10.0)
        if err is None and rows is not None:
            ok += 1
        else:
            errors[str(err).split(":", 1)[0]] += 1
    return {
        "checked": len(subset),
        "ok": ok,
        "rate": round(ok / max(len(subset), 1), 4),
        "error_breakdown": dict(errors),
    }


def build_bird_sql(verify_gold: bool = True) -> dict[str, Any]:
    """Build group-disjoint BIRD-SQL processed JSONL splits with rich official schemas."""
    paths = download_bird_assets()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load official rich schemas for all 11 dev DBs (DDL + column descriptions + examples)
    dev_rich_schemas: dict[str, str] = json.loads(
        paths["mini_dev_schemas"].read_text(encoding="utf-8")
    )
    col_meanings: dict[str, str] = json.loads(
        paths["train_col_meanings"].read_text(encoding="utf-8")
    )
    train_schema_map = _build_train_schema_map(col_meanings)

    # 1. Dev test set (11 unseen DBs, 1534 tasks)
    val_rows = json.loads(paths["validation_json"].read_text(encoding="utf-8"))
    test_dev: list[AlocaSample] = []
    dev_db_ids: set[str] = set()
    for idx, row in enumerate(val_rows):
        db_id = str(row["db_id"])
        dev_db_ids.add(db_id)
        db_path = paths["dev_db_root"] / db_id / f"{db_id}.sqlite"
        schema_txt = str(dev_rich_schemas.get(db_id, ""))
        if not schema_txt and db_path.exists():
            schema_txt = _build_rich_route_schema(db_path, db_id, {})
        test_dev.append(
            AlocaSample(
                id=f"bird_dev_{row.get('question_id', idx)}",
                domain="bird_sql",
                split="test_dev",
                group_id=db_id,
                prompt=_format_sql_prompt(
                    db_id=db_id,
                    question=str(row["question"]),
                    evidence=str(row.get("evidence", "")),
                    schema=schema_txt,
                ),
                system_prompt=SQL_SYSTEM_PROMPT,
                reference=str(row["SQL"]),
                metadata={
                    "db_id": db_id,
                    "db_path": str(db_path),
                    "question": str(row["question"]),
                    "evidence": str(row.get("evidence", "")),
                    "difficulty": row.get("difficulty"),
                    "schema_type": "official_rich_with_examples" if db_id in dev_rich_schemas else "fallback_ddl",
                },
            )
        )

    # 2. Mini-Dev 2026 SQLite test set (500 tasks)
    test_mini_dev: list[AlocaSample] = []
    mini_db_ids: set[str] = set()
    with paths["mini_dev_jsonl"].open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            db_id = str(row["db_id"])
            mini_db_ids.add(db_id)
            db_path = paths["dev_db_root"] / db_id / f"{db_id}.sqlite"
            schema_txt = str(dev_rich_schemas.get(db_id, ""))
            if not schema_txt and db_path.exists():
                schema_txt = _build_rich_route_schema(db_path, db_id, {})
            sql_ref = str(row.get("SQL") or row.get("sql") or "")
            test_mini_dev.append(
                AlocaSample(
                    id=f"bird_minidev_{row.get('question_id', idx)}",
                    domain="bird_sql",
                    split="test_mini_dev",
                    group_id=db_id,
                    prompt=_format_sql_prompt(
                        db_id=db_id,
                        question=str(row["question"]),
                        evidence=str(row.get("evidence", "")),
                        schema=schema_txt,
                    ),
                    system_prompt=SQL_SYSTEM_PROMPT,
                    reference=sql_ref,
                    metadata={
                        "db_id": db_id,
                        "db_path": str(db_path),
                        "question": str(row["question"]),
                        "evidence": str(row.get("evidence", "")),
                        "difficulty": row.get("difficulty"),
                        "schema_type": "official_rich_with_examples" if db_id in dev_rich_schemas else "fallback_ddl",
                    },
                )
            )

    # 3. Split bird23-train-filtered strictly by db_id into train vs route
    route_set = set(ROUTE_DB_IDS)
    excluded_set = set(EXCLUDED_DB_IDS) | dev_db_ids | mini_db_ids
    route_schemas: dict[str, str] = {}
    for db_id in ROUTE_DB_IDS:
        db_path = paths["route_db_root"] / db_id / f"{db_id}.sqlite"
        if db_path.exists():
            route_schemas[db_id] = _build_rich_route_schema(db_path, db_id, col_meanings)

    train_samples: list[AlocaSample] = []
    route_samples: list[AlocaSample] = []
    dropped_right_join = 0
    dropped_excluded = 0
    with paths["train_jsonl"].open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            db_id = str(row["db_id"])
            sql_ref = str(row["SQL"])
            if "right join" in sql_ref.lower():
                dropped_right_join += 1
                continue
            if db_id in excluded_set:
                dropped_excluded += 1
                continue
            if db_id in route_set:
                db_path = paths["route_db_root"] / db_id / f"{db_id}.sqlite"
                route_samples.append(
                    AlocaSample(
                        id=f"bird_route_{idx}",
                        domain="bird_sql",
                        split="route",
                        group_id=db_id,
                        prompt=_format_sql_prompt(
                            db_id=db_id,
                            question=str(row["question"]),
                            evidence=str(row.get("evidence", "")),
                            schema=route_schemas.get(db_id, ""),
                        ),
                        system_prompt=SQL_SYSTEM_PROMPT,
                        reference=sql_ref,
                        metadata={
                            "db_id": db_id,
                            "db_path": str(db_path),
                            "question": str(row["question"]),
                            "evidence": str(row.get("evidence", "")),
                            "schema_type": "rich_route_with_meanings_and_examples",
                        },
                    )
                )
            else:
                train_samples.append(
                    AlocaSample(
                        id=f"bird_train_{idx}",
                        domain="bird_sql",
                        split="train",
                        group_id=db_id,
                        prompt=_format_sql_prompt(
                            db_id=db_id,
                            question=str(row["question"]),
                            evidence=str(row.get("evidence", "")),
                            schema=train_schema_map.get(db_id, ""),
                        ),
                        system_prompt=SQL_SYSTEM_PROMPT,
                        reference=sql_ref,
                        metadata={
                            "db_id": db_id,
                            "question": str(row["question"]),
                            "evidence": str(row.get("evidence", "")),
                            "schema_type": "column_meanings" if db_id in train_schema_map else "none",
                        },
                    )
                )

    write_jsonl(OUT_DIR / "train.jsonl", train_samples)
    write_jsonl(OUT_DIR / "route.jsonl", route_samples)
    write_jsonl(OUT_DIR / "test_dev.jsonl", test_dev)
    write_jsonl(OUT_DIR / "test_mini_dev.jsonl", test_mini_dev)

    manifest: dict[str, Any] = {
        "schema_upgrade": "official_rich_with_examples_for_dev_and_route",
        "counts": {
            "train": len(train_samples),
            "route": len(route_samples),
            "test_dev": len(test_dev),
            "test_mini_dev": len(test_mini_dev),
        },
        "db_counts": {
            "train": len({s.group_id for s in train_samples}),
            "route": len({s.group_id for s in route_samples}),
            "test_dev": len(dev_db_ids),
            "test_mini_dev": len(mini_db_ids),
        },
        "dev_rich_schema_coverage": sum(
            1 for s in test_dev if s.metadata.get("schema_type") == "official_rich_with_examples"
        ),
        "mini_dev_rich_schema_coverage": sum(
            1 for s in test_mini_dev if s.metadata.get("schema_type") == "official_rich_with_examples"
        ),
        "train_schema_coverage": sum(
            1 for s in train_samples if s.metadata.get("schema_type") == "column_meanings"
        ),
        "route_db_ids": sorted({s.group_id for s in route_samples}),
        "dev_db_ids": sorted(dev_db_ids),
        "dropped_right_join": dropped_right_join,
        "dropped_excluded_db_overlap": dropped_excluded,
    }
    if verify_gold:
        manifest["gold_exec_sanity"] = {
            "route": _check_gold_execution(route_samples, max_check=80),
            "test_dev": _check_gold_execution(test_dev, max_check=80),
            "test_mini_dev": _check_gold_execution(test_mini_dev, max_check=80),
        }

    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    build_bird_sql(verify_gold=True)
