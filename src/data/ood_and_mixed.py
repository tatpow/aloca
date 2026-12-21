"""Build OOD control splits (IFBench, MMLU-Pro-420, IFEval, route_ood) and Mixed-A/B slices."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

from src.data.schemas import AlocaSample, read_jsonl, write_jsonl

OOD_OUT_DIR = Path("data/processed/ood")
MIXED_OUT_DIR = Path("data/processed/mixed")
BIRD_DEV_PATH = Path("data/processed/bird_sql/test_dev.jsonl")
BFCL_TEST_PATH = Path("data/processed/bfcl_tools/test_single_turn.jsonl")

HARD_NEGATIVE_CATEGORIES = {"computer science", "math", "engineering"}
TECH_KEYWORDS_RE = re.compile(
    r"\b(sql|database|table|query|select|join|api|json|function|schema|python|endpoint|parameter|argument|algorithm|code|server|client|syntax|object|array|string|hash|binary|compiler|program)\b",
    re.IGNORECASE,
)

MMLU_SYSTEM_PROMPT = (
    "Answer the multiple-choice question by selecting exactly one letter from the provided options. "
    "End your response with: Final Answer: <LETTER>."
)

MIXED_B_SYSTEM_PROMPT = (
    "You are a database tool-calling assistant. You MUST respond with exactly one "
    "<tool_call>{\"name\": \"execute_readonly_sql\", \"arguments\": {\"db_id\": \"...\", "
    "\"query\": \"...\", \"output_format\": \"json|csv|table\"}}</tool_call> block. "
    "Do not call any other tool."
)


def _format_mmlu_prompt(question: str, options: list[str]) -> str:
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(options))
    return f"Question:\n{question.strip()}\n\nOptions:\n{opts}\n\nProvide the final option letter."


def _build_mixed_b_tools(db_ids: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "name": "execute_readonly_sql",
            "description": "Execute a read-only SQLite query against a target database and return formatted rows.",
            "parameters": {
                "type": "object",
                "properties": {
                    "db_id": {"type": "string", "enum": sorted(set(db_ids))},
                    "query": {"type": "string", "description": "Valid SQLite SELECT/WITH query."},
                    "output_format": {"type": "string", "enum": ["json", "csv", "table"]},
                },
                "required": ["db_id", "query", "output_format"],
            },
        },
        {
            "name": "list_database_tables",
            "description": "List table names available in a database.",
            "parameters": {
                "type": "object",
                "properties": {"db_id": {"type": "string"}},
                "required": ["db_id"],
            },
        },
        {
            "name": "export_csv_report",
            "description": "Save an existing report ID to disk as a CSV file.",
            "parameters": {
                "type": "object",
                "properties": {"report_id": {"type": "string"}, "path": {"type": "string"}},
                "required": ["report_id", "path"],
            },
        },
        {
            "name": "search_api_docs",
            "description": "Search REST API documentation by keyword.",
            "parameters": {
                "type": "object",
                "properties": {"keyword": {"type": "string"}},
                "required": ["keyword"],
            },
        },
    ]


def build_ood_and_mixed(seed: int = 42) -> dict[str, Any]:
    """Download OOD benchmarks, create route_ood, and build Mixed-A & Mixed-B slices."""
    OOD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    MIXED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. IFBench (300)
    ifbench_ds = load_dataset("allenai/IFBench_test", split="train")
    ifbench_samples: list[AlocaSample] = []
    for idx, row in enumerate(ifbench_ds):
        ifbench_samples.append(
            AlocaSample(
                id=f"ifbench_{row.get('key', idx)}",
                domain="ood",
                split="test_ifbench",
                group_id="ifbench",
                prompt=str(row["prompt"]),
                reference={
                    "instruction_id_list": list(row.get("instruction_id_list", [])),
                    "kwargs": list(row.get("kwargs", [])),
                },
                metadata={"source": "allenai/IFBench_test", "target_route": 0},
            )
        )
    write_jsonl(OOD_OUT_DIR / "test_ifbench.jsonl", ifbench_samples)

    # 2. IFEval (541)
    ifeval_ds = load_dataset("google/IFEval", split="train")
    ifeval_samples: list[AlocaSample] = []
    for idx, row in enumerate(ifeval_ds):
        ifeval_samples.append(
            AlocaSample(
                id=f"ifeval_{row.get('key', idx)}",
                domain="ood",
                split="test_ifeval",
                group_id="ifeval",
                prompt=str(row["prompt"]),
                reference={
                    "instruction_id_list": list(row.get("instruction_id_list", [])),
                    "kwargs": list(row.get("kwargs", [])),
                },
                metadata={"source": "google/IFEval", "target_route": 0},
            )
        )
    write_jsonl(OOD_OUT_DIR / "test_ifeval.jsonl", ifeval_samples)

    # 3. MMLU-Pro stratified test (30 x 14 = 420) + disjoint route_ood (~600)
    mmlu_ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in mmlu_ds:
        by_cat[str(row["category"]).lower()].append(dict(row))

    mmlu_test: list[AlocaSample] = []
    route_ood: list[AlocaSample] = []
    hard_neg_candidates: list[AlocaSample] = []
    test_ids: set[str] = set()
    route_ood_src_ids: set[str] = set()

    for cat in sorted(by_cat.keys()):
        items = list(by_cat[cat])
        rng.shuffle(items)
        is_hn = cat in HARD_NEGATIVE_CATEGORIES
        for row in items[:30]:
            qid = f"mmlu_pro_{row['question_id']}"
            test_ids.add(qid)
            sample = AlocaSample(
                id=qid,
                domain="ood",
                split="test_mmlu_pro_420",
                group_id=cat,
                prompt=_format_mmlu_prompt(str(row["question"]), list(row["options"])),
                system_prompt=MMLU_SYSTEM_PROMPT,
                reference=str(row["answer"]),
                metadata={
                    "source": "TIGER-Lab/MMLU-Pro",
                    "category": cat,
                    "hard_negative": is_hn,
                    "target_route": 0,
                },
            )
            mmlu_test.append(sample)
            if is_hn and TECH_KEYWORDS_RE.search(str(row["question"])):
                hard_neg_candidates.append(sample)

        # Pull disjoint items for Stage 1B router k=0 training
        for row in items[30:75]:
            qid = f"mmlu_pro_{row['question_id']}"
            if qid in test_ids:
                continue
            route_ood_src_ids.add(qid)
            route_ood.append(
                AlocaSample(
                    id=f"route_{qid}",
                    domain="ood",
                    split="route_ood",
                    group_id=cat,
                    prompt=_format_mmlu_prompt(str(row["question"]), list(row["options"])),
                    system_prompt=MMLU_SYSTEM_PROMPT,
                    reference=str(row["answer"]),
                    metadata={
                        "source": "TIGER-Lab/MMLU-Pro",
                        "source_question_id": qid,
                        "category": cat,
                        "hard_negative": is_hn,
                        "target_route": 0,
                    },
                )
            )

        # Extra disjoint hard negatives for Mixed-A stratum A3 (never overlapping route_ood)
        if is_hn:
            for row in items[75:]:
                qid = f"mmlu_pro_{row['question_id']}"
                if qid in test_ids or qid in route_ood_src_ids:
                    continue
                if TECH_KEYWORDS_RE.search(str(row["question"])):
                    hard_neg_candidates.append(
                        AlocaSample(
                            id=qid,
                            domain="ood",
                            split="mixed_a_ood_pool",
                            group_id=cat,
                            prompt=_format_mmlu_prompt(str(row["question"]), list(row["options"])),
                            system_prompt=MMLU_SYSTEM_PROMPT,
                            reference=str(row["answer"]),
                            metadata={
                                "source": "TIGER-Lab/MMLU-Pro",
                                "category": cat,
                                "hard_negative": True,
                                "target_route": 0,
                            },
                        )
                    )

    write_jsonl(OOD_OUT_DIR / "test_mmlu_pro_420.jsonl", mmlu_test)
    write_jsonl(OOD_OUT_DIR / "route_ood.jsonl", route_ood)

    # 4. Mixed-A (150-180 lexically overlapping single-goal queries) from HELD-OUT test sets
    bird_dev = read_jsonl(BIRD_DEV_PATH) if BIRD_DEV_PATH.exists() else []
    bfcl_test = read_jsonl(BFCL_TEST_PATH) if BFCL_TEST_PATH.exists() else []
    mixed_a: list[AlocaSample] = []

    # Stratum A1: BIRD-dev SQL rephrased with API/endpoint vocabulary (true target: Skill 1 SQL)
    bird_pool = list(bird_dev)
    rng.shuffle(bird_pool)
    for row in bird_pool[:60]:
        q = row.get("metadata", {}).get("question", "")
        rephrased = (
            f"Formulate the backend data-service query for endpoint db='{row['group_id']}' "
            f"(parameters serialized downstream as JSON) to satisfy this request: {q}"
        )
        mixed_a.append(
            AlocaSample(
                id=f"mixed_a_sql_{row['id']}",
                domain="mixed_a",
                split="mixed_a",
                group_id=row["group_id"],
                prompt=row["prompt"].replace(f"Question: {q}", f"Question: {rephrased}"),
                system_prompt=row.get("system_prompt", ""),
                reference=row["reference"],
                metadata={
                    "true_skill": "bird_sql",
                    "target_route": 1,
                    "source_id": row["id"],
                    "db_id": row["metadata"]["db_id"],
                    "db_path": row["metadata"]["db_path"],
                },
            )
        )

    # Stratum A2: BFCL test items whose tool names/prompts contain DB/SQL vocabulary (true target: Skill 2 FC)
    bfcl_db_like = [
        r for r in bfcl_test
        if TECH_KEYWORDS_RE.search(r.get("metadata", {}).get("user_text", ""))
        and not r.get("metadata", {}).get("is_irrelevance", False)
    ]
    rng.shuffle(bfcl_db_like)
    for row in bfcl_db_like[:60]:
        mixed_a.append(
            AlocaSample(
                id=f"mixed_a_fc_{row['id']}",
                domain="mixed_a",
                split="mixed_a",
                group_id=row["group_id"],
                prompt=row["prompt"],
                system_prompt=row.get("system_prompt", ""),
                reference=row["reference"],
                metadata={
                    "true_skill": "bfcl_tools",
                    "target_route": 2,
                    "source_id": row["id"],
                    "test_category": row["metadata"]["test_category"],
                    "functions": row["metadata"]["functions"],
                },
            )
        )

    # Stratum A3: CS/Math/Engineering OOD items containing SQL/API/JSON keywords (true target: k=0)
    rng.shuffle(hard_neg_candidates)
    for s in hard_neg_candidates[:60]:
        mixed_a.append(
            AlocaSample(
                id=f"mixed_a_ood_{s.id}",
                domain="mixed_a",
                split="mixed_a",
                group_id=s.group_id,
                prompt=s.prompt,
                system_prompt=s.system_prompt,
                reference=s.reference,
                metadata={
                    "true_skill": "ood",
                    "target_route": 0,
                    "source_id": s.id,
                    "category": s.metadata["category"],
                },
            )
        )
    write_jsonl(MIXED_OUT_DIR / "mixed_a.jsonl", mixed_a)

    # 5. Mixed-B (120 compositional execute_readonly_sql tasks, joint AST x SQLite EX grader)
    formats = ("json", "csv", "table")
    all_dev_dbs = sorted({r["metadata"]["db_id"] for r in bird_dev}) if bird_dev else ["unknown"]
    tools_def = _build_mixed_b_tools(all_dev_dbs)
    mixed_b: list[AlocaSample] = []
    comp_pool = bird_pool[60:180]
    for i, row in enumerate(comp_pool):
        fmt = formats[i % len(formats)]
        db_id = row["metadata"]["db_id"]
        q = row["metadata"]["question"]
        prompt = (
            f"Available tools (JSON):\n{json.dumps(tools_def, ensure_ascii=False)}\n\n"
            f"{row['prompt']}\n\n"
            f"Invoke execute_readonly_sql for database '{db_id}' and return the result as output_format='{fmt}'."
        )
        mixed_b.append(
            AlocaSample(
                id=f"mixed_b_{i}_{row['id']}",
                domain="mixed_b",
                split="mixed_b",
                group_id=db_id,
                prompt=prompt,
                system_prompt=MIXED_B_SYSTEM_PROMPT,
                reference=row["reference"],
                metadata={
                    "expected_tool": "execute_readonly_sql",
                    "db_id": db_id,
                    "db_path": row["metadata"]["db_path"],
                    "output_format": fmt,
                    "source_id": row["id"],
                    "question": q,
                },
            )
        )
    write_jsonl(MIXED_OUT_DIR / "mixed_b.jsonl", mixed_b)

    manifest = {
        "ood_counts": {
            "test_ifbench": len(ifbench_samples),
            "test_ifeval": len(ifeval_samples),
            "test_mmlu_pro_420": len(mmlu_test),
            "route_ood": len(route_ood),
            "mmlu_pro_categories": len(by_cat),
        },
        "mixed_counts": {
            "mixed_a_total": len(mixed_a),
            "mixed_a_sql": sum(1 for s in mixed_a if s.metadata["true_skill"] == "bird_sql"),
            "mixed_a_fc": sum(1 for s in mixed_a if s.metadata["true_skill"] == "bfcl_tools"),
            "mixed_a_ood": sum(1 for s in mixed_a if s.metadata["true_skill"] == "ood"),
            "mixed_b_total": len(mixed_b),
        },
        "seed": seed,
    }
    (OOD_OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    build_ood_and_mixed(seed=42)
