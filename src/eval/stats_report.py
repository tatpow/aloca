"""Statistical significance and confidence interval reporting for Aloca experiments."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from src.data.schemas import read_jsonl
from src.profiling.resources import save_run_log

PREDS_ROOT = Path("results/preds")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute two-sided Wilson score confidence interval (defaults to 95%)."""
    if n <= 0:
        return 0.0, 0.0
    k = max(0, min(k, n))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return lo, hi


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value via binomial tail on discordant pairs (b, c).

    b = count where A passed and B failed.
    c = count where A failed and B passed.
    """
    if b < 0 or c < 0:
        raise ValueError("Discordant counts must be non-negative.")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial coefficients for lower tail and scale by 2^(-n) using ldexp to avoid float overflow
    tail = sum(math.comb(n, i) for i in range(k + 1))
    # For very large n where int->float could overflow, fall back to log-space summation
    try:
        p_one_sided = math.ldexp(float(tail), -n)
    except OverflowError:
        log_n_fact = math.lgamma(n + 1)
        log_2_n = n * math.log(2.0)
        p_one_sided = sum(
            math.exp(log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_2_n)
            for i in range(k + 1)
        )
    return min(1.0, 2.0 * p_one_sided)


def _resolve_pred_file(run_id: str, slice_name: str) -> Path | None:
    direct = PREDS_ROOT / run_id / f"{slice_name}.jsonl"
    if direct.exists():
        return direct
    # Allow matching B0 subsets from full B0 predictions
    fallbacks = {
        "ifeval_200": "ifeval",
        "mmlu_pro_140": "mmlu_pro_420",
    }
    if slice_name in fallbacks:
        fb = PREDS_ROOT / run_id / f"{fallbacks[slice_name]}.jsonl"
        if fb.exists():
            return fb
    return None


def _load_pred_map(path: Path, subset_ids: set[str] | None = None) -> dict[str, int]:
    rows = read_jsonl(path)
    out: dict[str, int] = {}
    for r in rows:
        rid = str(r["id"])
        if subset_ids is None or rid in subset_ids:
            out[rid] = int(r["passed"])
    return out


def _subset_ids_for_slice(slice_name: str) -> set[str] | None:
    mapping = {
        "ifeval_200": Path("data/processed/eval_subsets/ifeval_200.jsonl"),
        "mmlu_pro_140": Path("data/processed/eval_subsets/mmlu_pro_140.jsonl"),
    }
    p = mapping.get(slice_name)
    if p and p.exists():
        return {str(r["id"]) for r in read_jsonl(p)}
    return None


def compare_runs(
    run_a: str,
    run_b: str,
    slice_name: str,
    subset_ids: set[str] | None = None,
) -> dict[str, Any] | None:
    """Compare two runs on paired sample IDs using exact two-sided McNemar test."""
    pa = _resolve_pred_file(run_a, slice_name)
    pb = _resolve_pred_file(run_b, slice_name)
    if pa is None or pb is None:
        return None
    sub = subset_ids if subset_ids is not None else _subset_ids_for_slice(slice_name)
    map_a = _load_pred_map(pa, sub)
    map_b = _load_pred_map(pb, sub)
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return None

    ka = sum(map_a[i] for i in common)
    kb = sum(map_b[i] for i in common)
    n = len(common)
    a_only = sum(1 for i in common if map_a[i] == 1 and map_b[i] == 0)
    b_only = sum(1 for i in common if map_a[i] == 0 and map_b[i] == 1)
    p_val = mcnemar_exact(a_only, b_only)

    return {
        "run_a": run_a,
        "run_b": run_b,
        "slice": slice_name,
        "n_paired": n,
        "passed_a": ka,
        "passed_b": kb,
        "acc_a": round(ka / n, 4),
        "acc_b": round(kb / n, 4),
        "diff_pp": round((ka - kb) / n * 100.0, 2),
        "a_only": a_only,
        "b_only": b_only,
        "mcnemar_p": round(p_val, 6),
        "significant_05": bool(p_val < 0.05),
        "significant_01": bool(p_val < 0.01),
    }


def build_stats_report(out_path: Path) -> dict[str, Any]:
    """Scan available prediction runs and build Wilson CI + pairwise McNemar report."""
    candidate_runs = [
        "b0_qwen35_4b_bf16",
        "b0_qwen35_4b_4bit",
        "b1_univ_r16_qwen35_4b_bf16",
        "b1_univ_r16_qwen35_4b_4bit",
        "b2_univ_r32_qwen35_4b_bf16",
        "b3_ties_svd_qwen35_4b_bf16",
        "b3_ta_cat_qwen35_4b_bf16",
        "b4_sql_qwen35_4b_bf16",
        "b4_tools_qwen35_4b_bf16",
        "b4_biomed_qwen35_4b_bf16",
        "b4_biomed_s123_qwen35_4b_bf16",
        "b1_univ3_r16_qwen35_4b_bf16",
        "b3_3dom_ties_svd_qwen35_4b_bf16",
        "b5_qwen35_9b_4bit",
    ]
    slices = [
        "bird_dev_330",
        "bfcl_single_turn_strat",
        "biomed_mcqa_400",
        "mixed_b",
        "ifeval_200",
        "mmlu_pro_140",
    ]

    available_runs = [r for r in candidate_runs if (PREDS_ROOT / r).exists()]

    wilson_table: dict[str, dict[str, Any]] = {}
    for run_id in available_runs:
        wilson_table[run_id] = {}
        for s in slices:
            p = _resolve_pred_file(run_id, s)
            if p is None:
                continue
            sub = _subset_ids_for_slice(s)
            m = _load_pred_map(p, sub)
            if not m:
                continue
            n = len(m)
            k = sum(m.values())
            lo, hi = wilson_ci(k, n)
            wilson_table[run_id][s] = {
                "n": n,
                "passed": k,
                "acc": round(k / n, 4),
                "ci95_low": round(lo, 4),
                "ci95_high": round(hi, 4),
                "half_width_pp": round((hi - lo) / 2.0 * 100.0, 2),
            }

    key_pairs = [
        # H1 2-domain core comparisons
        ("b4_sql_qwen35_4b_bf16", "b0_qwen35_4b_bf16", "bird_dev_330"),
        ("b1_univ_r16_qwen35_4b_bf16", "b4_sql_qwen35_4b_bf16", "bird_dev_330"),
        ("b1_univ_r16_qwen35_4b_bf16", "b2_univ_r32_qwen35_4b_bf16", "bird_dev_330"),
        ("b4_sql_qwen35_4b_bf16", "b3_ties_svd_qwen35_4b_bf16", "bird_dev_330"),
        ("b4_sql_qwen35_4b_bf16", "b3_ta_cat_qwen35_4b_bf16", "bird_dev_330"),
        ("b4_tools_qwen35_4b_bf16", "b0_qwen35_4b_bf16", "bfcl_single_turn_strat"),
        ("b1_univ_r16_qwen35_4b_bf16", "b4_tools_qwen35_4b_bf16", "bfcl_single_turn_strat"),
        ("b1_univ_r16_qwen35_4b_bf16", "b2_univ_r32_qwen35_4b_bf16", "bfcl_single_turn_strat"),
        ("b4_tools_qwen35_4b_bf16", "b3_ties_svd_qwen35_4b_bf16", "bfcl_single_turn_strat"),
        ("b3_ta_cat_qwen35_4b_bf16", "b4_tools_qwen35_4b_bf16", "bfcl_single_turn_strat"),
        ("b2_univ_r32_qwen35_4b_bf16", "b4_sql_qwen35_4b_bf16", "mixed_b"),
        ("b4_sql_qwen35_4b_bf16", "b0_qwen35_4b_bf16", "mixed_b"),
        ("b1_univ_r16_qwen35_4b_bf16", "b0_qwen35_4b_bf16", "mmlu_pro_140"),
        ("b2_univ_r32_qwen35_4b_bf16", "b0_qwen35_4b_bf16", "mmlu_pro_140"),
        ("b3_ties_svd_qwen35_4b_bf16", "b0_qwen35_4b_bf16", "ifeval_200"),
        # B5 (Qwen3.5-9B 4-bit) Pareto comparisons
        ("b1_univ_r16_qwen35_4b_bf16", "b5_qwen35_9b_4bit", "bird_dev_330"),
        ("b4_sql_qwen35_4b_bf16", "b5_qwen35_9b_4bit", "bird_dev_330"),
        ("b1_univ_r16_qwen35_4b_bf16", "b5_qwen35_9b_4bit", "bfcl_single_turn_strat"),
        ("b4_tools_qwen35_4b_bf16", "b5_qwen35_9b_4bit", "bfcl_single_turn_strat"),
        ("b4_biomed_qwen35_4b_bf16", "b5_qwen35_9b_4bit", "biomed_mcqa_400"),
        ("b1_univ_r16_qwen35_4b_bf16", "b5_qwen35_9b_4bit", "mixed_b"),
        ("b1_univ_r16_qwen35_4b_4bit", "b0_qwen35_4b_4bit", "bird_dev_330"),
        ("b1_univ_r16_qwen35_4b_4bit", "b0_qwen35_4b_4bit", "bfcl_single_turn_strat"),
        ("b1_univ_r16_qwen35_4b_4bit", "b5_qwen35_9b_4bit", "bird_dev_330"),
        ("b1_univ_r16_qwen35_4b_4bit", "b5_qwen35_9b_4bit", "bfcl_single_turn_strat"),
        # 3-domain conflict comparisons (Biomed + SQL + Tools)
        ("b4_biomed_qwen35_4b_bf16", "b0_qwen35_4b_bf16", "biomed_mcqa_400"),
        ("b4_biomed_qwen35_4b_bf16", "b4_biomed_s123_qwen35_4b_bf16", "biomed_mcqa_400"),
        ("b4_biomed_qwen35_4b_bf16", "b1_univ3_r16_qwen35_4b_bf16", "biomed_mcqa_400"),
        ("b4_biomed_qwen35_4b_bf16", "b3_3dom_ties_svd_qwen35_4b_bf16", "biomed_mcqa_400"),
        ("b4_sql_qwen35_4b_bf16", "b1_univ3_r16_qwen35_4b_bf16", "bird_dev_330"),
        ("b4_sql_qwen35_4b_bf16", "b3_3dom_ties_svd_qwen35_4b_bf16", "bird_dev_330"),
        ("b4_tools_qwen35_4b_bf16", "b1_univ3_r16_qwen35_4b_bf16", "bfcl_single_turn_strat"),
        ("b4_tools_qwen35_4b_bf16", "b3_3dom_ties_svd_qwen35_4b_bf16", "bfcl_single_turn_strat"),
    ]

    comparisons: list[dict[str, Any]] = []
    for ra, rb, sl in key_pairs:
        res = compare_runs(ra, rb, sl)
        if res is not None:
            comparisons.append(res)

    report: dict[str, Any] = {
        "available_runs": available_runs,
        "wilson_ci_95": wilson_table,
        "mcnemar_comparisons": comparisons,
    }
    save_run_log(out_path, report)
    print(f"[Stats] Saved {len(comparisons)} pairwise McNemar comparisons to {out_path}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Wilson CI and exact McNemar report.")
    parser.add_argument("--out", type=Path, default=Path("results/h1_stats_report.json"))
    args = parser.parse_args()
    build_stats_report(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
