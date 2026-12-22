"""Create deterministic stratified evaluation subsets for fast, complete comparisons."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.data.schemas import read_jsonl, write_jsonl

OUT_DIR = Path("data/processed/eval_subsets")


def build_eval_subsets(
    seed: int = 42,
    bfcl_per_category: int = 50,
    bird_dev_per_db: int = 30,
    ifeval_n: int = 200,
    mmlu_pro_per_subject: int = 10,
) -> dict[str, Any]:
    """Build deterministic stratified subsets of BFCL-V4, BIRD-dev, IFEval, and MMLU-Pro."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. Stratified BFCL-V4 Single-Turn (up to 50 per category across all 13 categories)
    bfcl_rows = read_jsonl(Path("data/processed/bfcl_tools/test_single_turn.jsonl"))
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bfcl_rows:
        cat = str(r.get("metadata", {}).get("test_category", "unknown"))
        by_cat[cat].append(r)

    bfcl_subset: list[dict[str, Any]] = []
    bfcl_cat_counts: dict[str, int] = {}
    for cat in sorted(by_cat.keys()):
        items = list(by_cat[cat])
        rng.shuffle(items)
        picked = items[:bfcl_per_category]
        bfcl_subset.extend(picked)
        bfcl_cat_counts[cat] = len(picked)

    write_jsonl(OUT_DIR / "bfcl_single_turn_strat.jsonl", bfcl_subset)

    # 2. Stratified BIRD-dev (30 per unseen DB across all 11 DBs = 330)
    bird_rows = read_jsonl(Path("data/processed/bird_sql/test_dev.jsonl"))
    by_db: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bird_rows:
        by_db[str(r["group_id"])].append(r)

    bird_subset: list[dict[str, Any]] = []
    bird_db_counts: dict[str, int] = {}
    for db_id in sorted(by_db.keys()):
        items = list(by_db[db_id])
        rng.shuffle(items)
        picked = items[:bird_dev_per_db]
        bird_subset.extend(picked)
        bird_db_counts[db_id] = len(picked)

    write_jsonl(OUT_DIR / "bird_dev_330.jsonl", bird_subset)

    # 3. Deterministic IFEval-200 subset (shuffled with independent RNG seed=42)
    ifeval_rows = read_jsonl(Path("data/processed/ood/test_ifeval.jsonl"))
    rng_ifeval = random.Random(seed)
    ifeval_shuffled = list(ifeval_rows)
    rng_ifeval.shuffle(ifeval_shuffled)
    ifeval_subset = ifeval_shuffled[:ifeval_n]
    write_jsonl(OUT_DIR / "ifeval_200.jsonl", ifeval_subset)

    # 4. Stratified MMLU-Pro-140 subset (10 per subject across 14 subjects, seed=42)
    mmlu_rows = read_jsonl(Path("data/processed/ood/test_mmlu_pro_420.jsonl"))
    rng_mmlu = random.Random(seed)
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in mmlu_rows:
        subj = str(r.get("metadata", {}).get("category") or r.get("group_id") or "unknown")
        by_subject[subj].append(r)

    mmlu_subset: list[dict[str, Any]] = []
    mmlu_subj_counts: dict[str, int] = {}
    for subj in sorted(by_subject.keys()):
        items = list(by_subject[subj])
        rng_mmlu.shuffle(items)
        picked = items[:mmlu_pro_per_subject]
        mmlu_subset.extend(picked)
        mmlu_subj_counts[subj] = len(picked)
    write_jsonl(OUT_DIR / "mmlu_pro_140.jsonl", mmlu_subset)

    manifest = {
        "seed": seed,
        "bfcl_single_turn_strat": {
            "total": len(bfcl_subset),
            "per_category": bfcl_cat_counts,
        },
        "bird_dev_330": {
            "total": len(bird_subset),
            "per_db": bird_db_counts,
        },
        "ifeval_200": {
            "total": len(ifeval_subset),
        },
        "mmlu_pro_140": {
            "total": len(mmlu_subset),
            "per_subject": mmlu_subj_counts,
        },
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    build_eval_subsets()
