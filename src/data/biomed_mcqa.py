"""Prepare strictly group-disjoint Biomedicine (MedMCQA) splits for Aloca conflict testing."""

from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str((Path.cwd() / "models" / "hf_cache").resolve())

from datasets import load_dataset

from src.data.schemas import write_jsonl

OUT_DIR = Path("data/processed/biomed_mcqa")
LABELS = ["A", "B", "C", "D"]
SYSTEM_PROMPT = (
    "You are a biomedical and clinical medicine specialist. "
    "Provide a concise medical explanation and conclude with the final option letter "
    "in the exact format 'Answer: X' where X is A, B, C, or D."
)


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())).strip()


def _norm_group(topic: str | None, subject: str | None) -> str:
    t = (topic or "").strip()
    s = (subject or "").strip()
    raw = f"{s}::{t}" if t else (s or "general_medicine")
    return re.sub(r"[^a-z0-9_:]", "_", raw.lower()).strip("_") or "general_medicine"


def _format_user_prompt(row: dict[str, Any]) -> str:
    q = str(row.get("question", "")).strip()
    opts = [
        f"A. {str(row.get('opa', '')).strip()}",
        f"B. {str(row.get('opb', '')).strip()}",
        f"C. {str(row.get('opc', '')).strip()}",
        f"D. {str(row.get('opd', '')).strip()}",
    ]
    return f"Question: {q}\n\nOptions:\n" + "\n".join(opts)


def build_biomed_mcqa_splits(
    seed: int = 42,
    test_total: int = 400,
    route_group_frac: float = 0.10,
    max_train: int = 12000,
) -> dict[str, Any]:
    """Download openlifescienceai/medmcqa and build group-disjoint train/route/test_400 splits."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    print("[MedMCQA] Loading openlifescienceai/medmcqa (train + validation)...", flush=True)
    ds_val = load_dataset("openlifescienceai/medmcqa", split="validation")
    ds_train = load_dataset("openlifescienceai/medmcqa", split="train")

    # Collect normalized validation questions to prevent any exact overlap with train/route
    val_norm_qs: set[str] = set()
    val_by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ds_val:
        nq = _norm_text(str(row.get("question", "")))
        if nq:
            val_norm_qs.add(nq)
        cop = row.get("cop")
        if cop not in (0, 1, 2, 3):
            continue
        if not nq:
            continue
        subj = str(row.get("subject_name") or "Other").strip() or "Other"
        val_by_subject[subj].append(row)

    # Stratified sample across subjects to reach exact test_total=400
    test_rows: list[dict[str, Any]] = []
    subjects = sorted(val_by_subject.keys())
    for subj in subjects:
        rng.shuffle(val_by_subject[subj])

    # Round-robin pick for balanced subject coverage up to test_total
    idx_map = {subj: 0 for subj in subjects}
    seen_test_qs: set[str] = set()
    while len(test_rows) < test_total:
        progressed = False
        for subj in subjects:
            if len(test_rows) >= test_total:
                break
            pool = val_by_subject[subj]
            while idx_map[subj] < len(pool):
                row = pool[idx_map[subj]]
                idx_map[subj] += 1
                nq = _norm_text(str(row.get("question", "")))
                if nq in seen_test_qs:
                    continue
                seen_test_qs.add(nq)
                cop = int(row["cop"])
                test_rows.append(
                    {
                        "id": f"medmcqa_test_{row.get('id', len(test_rows))}",
                        "domain": "biomed_mcqa",
                        "split": "test",
                        "group_id": _norm_group(row.get("topic_name"), row.get("subject_name")),
                        "system_prompt": SYSTEM_PROMPT,
                        "prompt": _format_user_prompt(row),
                        "reference": LABELS[cop],
                        "metadata": {
                            "subject_name": subj,
                            "topic_name": str(row.get("topic_name") or ""),
                            "choice_type": str(row.get("choice_type") or ""),
                            "question_norm": nq,
                        },
                    }
                )
                progressed = True
                break
        if not progressed:
            break

    # Filter clean single-choice train candidates with concise explanations, deduplicated vs validation
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_train_qs: set[str] = set()
    skipped_val_dup = 0
    skipped_filter = 0

    for row in ds_train:
        if str(row.get("choice_type") or "") != "single":
            skipped_filter += 1
            continue
        cop = row.get("cop")
        if cop not in (0, 1, 2, 3):
            skipped_filter += 1
            continue
        exp = str(row.get("exp") or "").strip()
        if not (60 <= len(exp) <= 900):
            skipped_filter += 1
            continue
        nq = _norm_text(str(row.get("question", "")))
        if not nq or nq in val_norm_qs:
            skipped_val_dup += 1
            continue
        if nq in seen_train_qs:
            continue
        seen_train_qs.add(nq)
        gid = _norm_group(row.get("topic_name"), row.get("subject_name"))
        subj = str(row.get("subject_name") or "Other").strip() or "Other"
        by_group[gid].append(
            {
                "id": f"medmcqa_{row.get('id', len(seen_train_qs))}",
                "domain": "biomed_mcqa",
                "group_id": gid,
                "system_prompt": SYSTEM_PROMPT,
                "prompt": _format_user_prompt(row),
                "reference": LABELS[int(cop)],
                "metadata": {
                    "subject_name": subj,
                    "topic_name": str(row.get("topic_name") or ""),
                    "explanation": exp,
                    "question_norm": nq,
                },
            }
        )

    # Strictly group-disjoint split between train and route
    groups = sorted(by_group.keys())
    rng.shuffle(groups)
    n_route_groups = max(1, int(round(len(groups) * route_group_frac)))
    route_groups = set(groups[:n_route_groups])

    train_rows: list[dict[str, Any]] = []
    route_rows: list[dict[str, Any]] = []
    for gid in groups:
        for rec in by_group[gid]:
            if gid in route_groups:
                rec["split"] = "route"
                route_rows.append(rec)
            else:
                rec["split"] = "train"
                train_rows.append(rec)

    rng.shuffle(train_rows)
    rng.shuffle(route_rows)
    if max_train is not None and len(train_rows) > max_train:
        train_rows = train_rows[:max_train]

    write_jsonl(OUT_DIR / "train.jsonl", train_rows)
    write_jsonl(OUT_DIR / "route.jsonl", route_rows)
    write_jsonl(OUT_DIR / "test_400.jsonl", test_rows)

    manifest = {
        "source": "openlifescienceai/medmcqa",
        "seed": seed,
        "train_count": len(train_rows),
        "route_count": len(route_rows),
        "test_400_count": len(test_rows),
        "total_groups": len(groups),
        "route_groups": len(route_groups),
        "skipped_val_duplicates": skipped_val_dup,
        "skipped_filter": skipped_filter,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


if __name__ == "__main__":
    build_biomed_mcqa_splits()
