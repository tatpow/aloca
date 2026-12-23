"""Anti-leakage auditor verifying zero group, schema, or ID overlap across Aloca splits."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.data.schemas import read_jsonl
from src.profiling.resources import save_run_log

BIRD_DIR = Path("data/processed/bird_sql")
BFCL_DIR = Path("data/processed/bfcl_tools")
OOD_DIR = Path("data/processed/ood")
MIXED_DIR = Path("data/processed/mixed")
BIOMED_DIR = Path("data/processed/biomed_mcqa")
AUDIT_PATH = Path("results/anti_leakage_audit.json")


def _norm_func(name: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", (name or "").strip().lower())


def audit_bird_splits(bird_dir: Path = BIRD_DIR) -> dict[str, Any]:
    """Verify zero db_id overlap across BIRD train, route, and dev/mini-dev test sets."""
    splits = {
        name: read_jsonl(bird_dir / f"{name}.jsonl")
        for name in ("train", "route", "test_dev", "test_mini_dev")
    }
    dbs = {k: {r["group_id"] for r in rows} for k, rows in splits.items()}
    overlaps = {
        "train_vs_route": sorted(dbs["train"] & dbs["route"]),
        "train_vs_test_dev": sorted(dbs["train"] & dbs["test_dev"]),
        "train_vs_test_mini_dev": sorted(dbs["train"] & dbs["test_mini_dev"]),
        "route_vs_test_dev": sorted(dbs["route"] & dbs["test_dev"]),
        "route_vs_test_mini_dev": sorted(dbs["route"] & dbs["test_mini_dev"]),
    }
    violations = sum(len(v) for v in overlaps.values())
    return {
        "passed": violations == 0,
        "violations": violations,
        "db_counts": {k: len(v) for k, v in dbs.items()},
        "sample_counts": {k: len(v) for k, v in splits.items()},
        "overlaps": overlaps,
    }


def audit_bfcl_splits(bfcl_dir: Path = BFCL_DIR) -> dict[str, Any]:
    """Verify zero API-cluster overlap (train vs route) and zero BFCL-V4 test func overlap."""
    train = read_jsonl(bfcl_dir / "train.jsonl")
    route = read_jsonl(bfcl_dir / "route.jsonl")
    test_single = read_jsonl(bfcl_dir / "test_single_turn.jsonl")
    test_multi = read_jsonl(bfcl_dir / "test_multi_turn.jsonl")

    train_clusters = {r["group_id"] for r in train}
    route_clusters = {r["group_id"] for r in route}
    cluster_overlap = sorted(train_clusters & route_clusters)

    test_funcs: set[str] = set()
    for r in test_single:
        for fn in r.get("metadata", {}).get("function_names", []):
            test_funcs.add(_norm_func(fn))

    train_funcs: set[str] = set()
    for r in train:
        for fn in r.get("metadata", {}).get("function_names", []):
            train_funcs.add(_norm_func(fn))

    route_funcs: set[str] = set()
    for r in route:
        for fn in r.get("metadata", {}).get("function_names", []):
            route_funcs.add(_norm_func(fn))

    func_overlap_train = sorted(train_funcs & test_funcs)
    func_overlap_route = sorted(route_funcs & test_funcs)

    violations = len(cluster_overlap) + len(func_overlap_train) + len(func_overlap_route)
    return {
        "passed": violations == 0,
        "violations": violations,
        "sample_counts": {
            "train": len(train),
            "route": len(route),
            "test_single_turn": len(test_single),
            "test_multi_turn": len(test_multi),
        },
        "overlaps": {
            "train_vs_route_clusters": cluster_overlap,
            "train_vs_test_functions": func_overlap_train[:20],
            "route_vs_test_functions": func_overlap_route[:20],
        },
    }


def audit_ood_and_mixed(
    ood_dir: Path = OOD_DIR,
    mixed_dir: Path = MIXED_DIR,
    bird_dir: Path = BIRD_DIR,
) -> dict[str, Any]:
    """Verify zero leakage between route_ood and OOD test sets, and mixed vs train/route."""
    route_ood = read_jsonl(ood_dir / "route_ood.jsonl")
    test_mmlu = read_jsonl(ood_dir / "test_mmlu_pro_420.jsonl")
    mixed_a = read_jsonl(mixed_dir / "mixed_a.jsonl")
    mixed_b = read_jsonl(mixed_dir / "mixed_b.jsonl")
    bird_train_dbs = {r["group_id"] for r in read_jsonl(bird_dir / "train.jsonl")}
    bird_route_dbs = {r["group_id"] for r in read_jsonl(bird_dir / "route.jsonl")}

    route_ood_src = {r["metadata"]["source_question_id"] for r in route_ood}
    test_mmlu_ids = {r["id"] for r in test_mmlu}
    ood_overlap = sorted(route_ood_src & test_mmlu_ids)

    mixed_sql_dbs = {
        r["metadata"]["db_id"]
        for r in mixed_a
        if r.get("metadata", {}).get("true_skill") == "bird_sql"
    } | {r["metadata"]["db_id"] for r in mixed_b}
    mixed_vs_bird_train = sorted(mixed_sql_dbs & bird_train_dbs)
    mixed_vs_bird_route = sorted(mixed_sql_dbs & bird_route_dbs)

    violations = len(ood_overlap) + len(mixed_vs_bird_train) + len(mixed_vs_bird_route)
    return {
        "passed": violations == 0,
        "violations": violations,
        "overlaps": {
            "route_ood_vs_test_mmlu_pro": ood_overlap,
            "mixed_vs_bird_train_dbs": mixed_vs_bird_train,
            "mixed_vs_bird_route_dbs": mixed_vs_bird_route,
        },
    }


def audit_biomed_splits(biomed_dir: Path = BIOMED_DIR) -> dict[str, Any]:
    """Verify zero group overlap (train vs route) and zero normalized question overlap across splits."""
    if not (biomed_dir / "train.jsonl").exists():
        return {"passed": True, "violations": 0, "skipped": True}
    splits = {
        name: read_jsonl(biomed_dir / f"{name}.jsonl")
        for name in ("train", "route", "test_400")
    }
    groups = {k: {r["group_id"] for r in rows} for k, rows in splits.items()}
    qs = {
        k: {str(r.get("metadata", {}).get("question_norm", "")) for r in rows if r.get("metadata", {}).get("question_norm")}
        for k, rows in splits.items()
    }
    overlaps = {
        "train_vs_route_groups": sorted(groups["train"] & groups["route"]),
        "train_vs_route_questions": sorted(qs["train"] & qs["route"])[:20],
        "train_vs_test_questions": sorted(qs["train"] & qs["test_400"])[:20],
        "route_vs_test_questions": sorted(qs["route"] & qs["test_400"])[:20],
    }
    violations = sum(
        [
            len(groups["train"] & groups["route"]),
            len(qs["train"] & qs["route"]),
            len(qs["train"] & qs["test_400"]),
            len(qs["route"] & qs["test_400"]),
        ]
    )
    return {
        "passed": violations == 0,
        "violations": violations,
        "sample_counts": {k: len(v) for k, v in splits.items()},
        "group_counts": {k: len(v) for k, v in groups.items()},
        "overlaps": overlaps,
    }


def run_full_audit(save_path: Path = AUDIT_PATH) -> dict[str, Any]:
    """Run all anti-leakage checks and persist an immutable JSON audit report."""
    bird = audit_bird_splits()
    bfcl = audit_bfcl_splits()
    ood_mixed = audit_ood_and_mixed()
    biomed = audit_biomed_splits()
    total_violations = (
        bird["violations"] + bfcl["violations"] + ood_mixed["violations"] + biomed["violations"]
    )
    report = {
        "overall_passed": total_violations == 0,
        "total_violations": total_violations,
        "bird_sql": bird,
        "bfcl_tools": bfcl,
        "ood_and_mixed": ood_mixed,
        "biomed_mcqa": biomed,
    }
    save_run_log(save_path, report)
    print(json.dumps(report, indent=2))
    if not report["overall_passed"]:
        raise SystemExit(f"Anti-leakage audit FAILED with {total_violations} violations!")
    return report


if __name__ == "__main__":
    run_full_audit()
