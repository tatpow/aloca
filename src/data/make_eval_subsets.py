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
) -> dict[str, Any]:
    """Build deterministic stratified subsets of BFCL-V4 Single-Turn and BIRD-dev."""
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
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    build_eval_subsets()
