"""Stage 1B Router Experiment (R1 Domain vs R2 Utility with k=0) and real hot-swap latency benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any

if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str((Path.cwd() / "models" / "hf_cache").resolve())
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from peft import PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.schemas import read_jsonl
from src.eval.bfcl_grader import grade_bfcl_single_turn, parse_tool_calls
from src.eval.ood_grader import grade_instruction_following, grade_mmlu_pro
from src.eval.sql_grader import grade_bird_sql
from src.profiling.resources import save_run_log

ROUTE_LABEL_NAMES = {
    0: "ood",
    1: "bird_sql",
    2: "bfcl_tools",
    3: "biomed_mcqa",
}

ADAPTER_PATHS: dict[int, Path] = {
    1: Path("checkpoints/aloca_4b_sql_s42"),
    2: Path("checkpoints/aloca_4b_tools_s42"),
    3: Path("checkpoints/aloca_4b_biomed_s42"),
}

TEST_SLICES: dict[str, tuple[int, Path, int]] = {
    "bird_dev_330": (1, Path("data/processed/eval_subsets/bird_dev_330.jsonl"), 256),
    "bfcl_single_turn_strat": (2, Path("data/processed/eval_subsets/bfcl_single_turn_strat.jsonl"), 256),
    "biomed_mcqa_400": (3, Path("data/processed/biomed_mcqa/test_400.jsonl"), 256),
    "ifeval_200": (0, Path("data/processed/eval_subsets/ifeval_200.jsonl"), 512),
    "mmlu_pro_140": (0, Path("data/processed/eval_subsets/mmlu_pro_140.jsonl"), 512),
}

PREDS_ROOT = Path("results/preds")


def make_tfidf_router(class_weight: str | None = None) -> Pipeline:
    """Build lightweight CPU TF-IDF + LogisticRegression per-query router (0 MiB GPU VRAM)."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=42)),
        ]
    )


def assign_utility_label(utilities: dict[int, int], preferred_k: int | None = None) -> int:
    """Return optimal adapter index k* in {0..K} with explicit abstention k=0.

    Returns 0 if base (k=0) already solves the query or no adapter strictly beats base.
    If ``preferred_k`` (> 0) strictly beats base, prefer it on ties instead of integer order.
    """
    u0 = int(utilities.get(0, 0))
    if preferred_k is not None and preferred_k > 0 and int(utilities.get(preferred_k, 0)) > u0:
        return int(preferred_k)
    best_k = 0
    best_u = u0
    for k in sorted(utilities):
        if k == 0:
            continue
        uk = int(utilities[k])
        if uk > best_u:
            best_u = uk
            best_k = k
    return best_k


def _percentile_ms(samples_s: list[float]) -> dict[str, float]:
    arr = np.array(samples_s, dtype=np.float64) * 1000.0
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


def _row_text(row: dict[str, Any]) -> str:
    return str(row.get("prompt", ""))


def load_d_route(seed: int = 42, max_per_class: int = 1000) -> list[dict[str, Any]]:
    """Load strictly disjoint D_route pool across all 3 skills + OOD (k=0)."""
    rng = random.Random(seed)
    sources = [
        (0, Path("data/processed/ood/route_ood.jsonl")),
        (1, Path("data/processed/bird_sql/route.jsonl")),
        (2, Path("data/processed/bfcl_tools/route.jsonl")),
        (3, Path("data/processed/biomed_mcqa/route.jsonl")),
    ]
    out: list[dict[str, Any]] = []
    for label, path in sources:
        rows = read_jsonl(path)
        rng.shuffle(rows)
        for r in rows[:max_per_class]:
            rec = dict(r)
            rec["route_label"] = label
            out.append(rec)
    rng.shuffle(out)
    return out


def _grade_any(row: dict[str, Any], pred_text: str, model_id: str) -> int:
    domain = row.get("domain")
    if domain == "bird_sql" or row.get("route_label") == 1:
        return int(grade_bird_sql(Path(row["metadata"]["db_path"]), pred_text, str(row["reference"]))["passed"])
    if domain == "bfcl_tools" or row.get("route_label") == 2:
        meta = row.get("metadata", {})
        if "functions" in meta and "test_category" in meta:
            return int(
                grade_bfcl_single_turn(
                    model_output=pred_text,
                    func_descriptions=meta["functions"],
                    possible_answer=row["reference"],
                    test_category=meta["test_category"],
                    model_name=model_id,
                )["passed"]
            )
        # Fallback for route.jsonl rows without AST schema descriptors: exact parsed tool-call match
        pred_calls = parse_tool_calls(pred_text)
        gold_calls = parse_tool_calls(str(row.get("reference", "")))
        if not gold_calls:
            return int(not pred_calls)
        return int(pred_calls == gold_calls)
    if domain == "biomed_mcqa" or row.get("route_label") == 3:
        return int(grade_mmlu_pro(model_output=pred_text, gold_letter=str(row["reference"]))["passed"])
    # OOD route / test rows
    ref = row.get("reference")
    if isinstance(ref, dict) and "instruction_id_list" in ref:
        return int(
            grade_instruction_following(pred_text, ref["instruction_id_list"], ref["kwargs"])["passed"]
        )
    return int(grade_mmlu_pro(model_output=pred_text, gold_letter=str(ref))["passed"])


def _format_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    messages: list[dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_prompt})
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _eval_rows_with_model(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    model_id: str,
    max_new_tokens: int = 256,
) -> dict[str, int]:
    """Run deterministic single-item/small-batch greedy inference and return {id: passed}."""
    results: dict[str, int] = {}
    for row in rows:
        prompt = _format_prompt(tokenizer, str(row.get("system_prompt", "")), str(row["prompt"]))
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to("cuda:0")
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0, in_len:]
        pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        results[str(row["id"])] = _grade_any(row, pred_text, model_id)
        del inputs, out
    torch.cuda.empty_cache()
    return results


def _load_saved_pred_map(run_id: str, slice_name: str) -> dict[str, int]:
    p = PREDS_ROOT / run_id / f"{slice_name}.jsonl"
    if not p.exists() and slice_name == "ifeval_200":
        p = PREDS_ROOT / run_id / "ifeval.jsonl"
    if not p.exists() and slice_name == "mmlu_pro_140":
        p = PREDS_ROOT / run_id / "mmlu_pro_420.jsonl"
    if not p.exists():
        return {}
    return {str(r["id"]): int(r["passed"]) for r in read_jsonl(p)}


def benchmark_hot_swap(model_id: str, n_iters: int = 15) -> dict[str, Any]:
    """Measure real NVMe SSD cold-load, RAM warm-load, and k=0 disable_adapter latency on GPU."""
    print(f"[SwapBench] Loading {model_id} (bf16) for {n_iters}-iter swap latency benchmark...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False, use_kernels=False
    )
    peft_model = PeftModel.from_pretrained(base, str(ADAPTER_PATHS[1]), adapter_name="active")
    peft_model.eval()
    torch.cuda.synchronize()
    vram_before = torch.cuda.memory_allocated() / (1024**2)

    adapter_files = [ADAPTER_PATHS[k] / "adapter_model.safetensors" for k in (1, 2, 3)]
    # Preload into host CPU RAM dict for warm-load timing
    ram_sds = [load_file(str(f), device="cpu") for f in adapter_files]

    # Warmup
    set_peft_model_state_dict(peft_model, ram_sds[0], adapter_name="active")
    torch.cuda.synchronize()

    ssd_times: list[float] = []
    ram_times: list[float] = []
    disable_times: list[float] = []

    for i in range(n_iters):
        idx = i % len(adapter_files)
        # 1. Cold SSD load -> GPU
        t0 = time.perf_counter()
        sd = load_file(str(adapter_files[idx]), device="cpu")
        set_peft_model_state_dict(peft_model, sd, adapter_name="active")
        torch.cuda.synchronize()
        ssd_times.append(time.perf_counter() - t0)
        del sd

        # 2. Warm RAM -> GPU
        t1 = time.perf_counter()
        set_peft_model_state_dict(peft_model, ram_sds[idx], adapter_name="active")
        torch.cuda.synchronize()
        ram_times.append(time.perf_counter() - t1)

        # 3. k=0 disable_adapter toggle
        t2 = time.perf_counter()
        with peft_model.disable_adapter():
            pass
        torch.cuda.synchronize()
        disable_times.append(time.perf_counter() - t2)

    peak_vram = torch.cuda.max_memory_allocated() / (1024**2)
    del peft_model, base, ram_sds
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "n_iters": n_iters,
        "vram_before_swap_mb": round(vram_before, 2),
        "peak_vram_during_swap_mb": round(peak_vram, 2),
        "swap_vram_delta_mb": round(max(0.0, peak_vram - vram_before), 2),
        "ssd_cold_load": _percentile_ms(ssd_times),
        "ram_warm_load": _percentile_ms(ram_times),
        "k0_disable_adapter": _percentile_ms(disable_times),
    }


def run_stage1b(
    model_id: str = "Qwen/Qwen3.5-4B",
    cal_per_class: int = 50,
    seed: int = 42,
    out_path: Path = Path("results/stage1b_router_summary.json"),
) -> dict[str, Any]:
    """Run R1 Domain vs R2 Utility routers, exact end-to-end test eval, and hot-swap benchmark."""
    d_route = load_d_route(seed=seed, max_per_class=1000)
    x_route = [_row_text(r) for r in d_route]
    y_route = np.array([int(r["route_label"]) for r in d_route])
    print(f"[Router] Loaded D_route={len(d_route)} samples across {len(set(y_route))} classes", flush=True)

    # 1. R1 Domain Router (5-fold CV + full fit on D_route)
    r1 = make_tfidf_router(class_weight=None)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    r1_cv_scores = cross_val_score(r1, x_route, y_route, cv=cv, scoring="accuracy")
    r1.fit(x_route, y_route)
    print(f"[Router] R1 5-fold CV acc = {r1_cv_scores.mean()*100:.2f}% (+/- {r1_cv_scores.std()*100:.2f}%)", flush=True)

    # 2. Build D_route_cal (stratified cal_per_class per class) & cache real GPU utilities u(x, k)
    rng = random.Random(seed)
    cal_rows: list[dict[str, Any]] = []
    for k in (0, 1, 2, 3):
        pool = [r for r in d_route if int(r["route_label"]) == k]
        rng.shuffle(pool)
        cal_rows.extend(pool[:cal_per_class])

    cal_cache_path = PREDS_ROOT / "route_cal" / "utilities_4b.json"
    cal_cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cal_cache_path.exists():
        cal_utils: dict[str, dict[str, int]] = json.loads(cal_cache_path.read_text(encoding="utf-8"))
    else:
        cal_utils = {str(r["id"]): {} for r in cal_rows}

    need_cal = any(str(k) not in cal_utils.get(str(r["id"]), {}) for r in cal_rows for k in (0, 1, 2, 3))

    # Load test bench (3 domains + 2 OOD slices = 1,626 rows)
    test_rows: list[dict[str, Any]] = []
    test_true_labels: list[int] = []
    test_slice_names: list[str] = []
    for sname, (lbl, path, _) in TEST_SLICES.items():
        for r in read_jsonl(path):
            test_rows.append(r)
            test_true_labels.append(lbl)
            test_slice_names.append(sname)

    x_test = [_row_text(r) for r in test_rows]
    y_test = np.array(test_true_labels)

    # Measure R1 inference latency per query on CPU
    r1_lat: list[float] = []
    for q in x_test[:200]:
        t0 = time.perf_counter()
        _ = r1.predict([q])
        r1_lat.append(time.perf_counter() - t0)
    r1_preds = r1.predict(x_test)

    # Saved prediction maps for exact end-to-end evaluation
    run_id_for_k = {
        0: "b0_qwen35_4b_bf16",
        1: "b4_sql_qwen35_4b_bf16",
        2: "b4_tools_qwen35_4b_bf16",
        3: "b4_biomed_qwen35_4b_bf16",
    }
    pred_maps: dict[tuple[int, str], dict[str, int]] = {}
    for k, rid in run_id_for_k.items():
        for sname in TEST_SLICES:
            pred_maps[(k, sname)] = _load_saved_pred_map(rid, sname)

    # Populate calibration utilities on GPU if needed
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if need_cal:
        print(f"[Router] Computing real utilities u(x,k) on D_route_cal ({len(cal_rows)} x 4)...", flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False, use_kernels=True
        )
        base.eval()
        # k = 0 base
        todo0 = [r for r in cal_rows if "0" not in cal_utils.get(str(r["id"]), {})]
        if todo0:
            res0 = _eval_rows_with_model(base, tokenizer, todo0, model_id)
            for rid, val in res0.items():
                cal_utils.setdefault(rid, {})["0"] = int(val)
            cal_cache_path.write_text(json.dumps(cal_utils, indent=2), encoding="utf-8")
            print(f"  [Cal] k=0 done ({len(todo0)} rows)", flush=True)

        # k = 1, 2, 3 specialists
        for k in (1, 2, 3):
            todok = [r for r in cal_rows if str(k) not in cal_utils.get(str(r["id"]), {})]
            if not todok:
                continue
            pm = PeftModel.from_pretrained(base, str(ADAPTER_PATHS[k]))
            pm.eval()
            resk = _eval_rows_with_model(pm, tokenizer, todok, model_id)
            for rid, val in resk.items():
                cal_utils.setdefault(rid, {})[str(k)] = int(val)
            cal_cache_path.write_text(json.dumps(cal_utils, indent=2), encoding="utf-8")
            base = pm.unload()
            torch.cuda.empty_cache()
            print(f"  [Cal] k={k} done ({len(todok)} rows)", flush=True)

        del base
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Train Domain-Gated Utility Router (R2) on cached real utilities u(x, k) from D_route_cal
    k_star_vals = [
        assign_utility_label(
            {int(k): int(v) for k, v in cal_utils[str(r["id"])].items()},
            preferred_k=int(r["route_label"]),
        )
        for r in cal_rows
    ]
    k_star_dist = {int(k): int(sum(1 for x in k_star_vals if x == k)) for k in (0, 1, 2, 3)}
    print(f"[Router] D_route_cal optimal k* distribution (domain-tiebreak): {k_star_dist}", flush=True)

    # Per-domain mean net gain and per-query binary gain estimator g_k(x) = P(u(x,k) > u(x,0) | x)
    domain_net_gain: dict[int, float] = {}
    gain_estimators: dict[int, Pipeline | None] = {}
    for k in (1, 2, 3):
        dom_rows = [r for r in cal_rows if int(r["route_label"]) == k]
        gains = [
            int(cal_utils[str(r["id"])][str(k)]) - int(cal_utils[str(r["id"])]["0"])
            for r in dom_rows
        ]
        y_pos = np.array([1 if g > 0 else 0 for g in gains])
        domain_net_gain[k] = round(float(np.mean(gains)), 4) if gains else 0.0
        if len(set(y_pos)) >= 2:
            est = make_tfidf_router(class_weight=None)
            est.fit([_row_text(r) for r in dom_rows], y_pos)
            gain_estimators[k] = est
        else:
            gain_estimators[k] = None
    print(f"[Router] Per-domain empirical net gain on D_route_cal: {domain_net_gain}", flush=True)

    def _predict_r2(texts: list[str], dom_preds: np.ndarray, tau: float) -> np.ndarray:
        out_preds = np.zeros(len(texts), dtype=int)
        for i, (txt, d_hat) in enumerate(zip(texts, dom_preds)):
            d = int(d_hat)
            if d == 0:
                out_preds[i] = 0
                continue
            est = gain_estimators.get(d)
            if est is None:
                score = max(0.0, domain_net_gain.get(d, 0.0))
            else:
                score = float(est.predict_proba([txt])[0, 1])
            out_preds[i] = d if score >= tau else 0
        return out_preds

    r2_lat: list[float] = []
    for q, dh in zip(x_test[:200], r1_preds[:200]):
        t0 = time.perf_counter()
        _ = _predict_r2([q], np.array([dh]), tau=0.25)
        r2_lat.append(time.perf_counter() - t0)
    r2_preds = _predict_r2(x_test, r1_preds, tau=0.25)

    # Identify any exact misrouted (k_hat, test_row) missing from cached predictions
    missing_by_k: dict[int, list[tuple[str, dict[str, Any]]]] = {0: [], 1: [], 2: [], 3: []}
    seen_missing: set[tuple[int, str]] = set()
    for preds in (r1_preds, r2_preds):
        for k_hat, row, sname in zip(preds, test_rows, test_slice_names):
            rid = str(row["id"])
            k_int = int(k_hat)
            if rid not in pred_maps[(k_int, sname)] and (k_int, rid) not in seen_missing:
                seen_missing.add((k_int, rid))
                missing_by_k[k_int].append((sname, row))

    total_missing = sum(len(v) for v in missing_by_k.values())
    print(f"[Router] Evaluating {total_missing} exact misrouted (k_hat, test_id) pairs on GPU...", flush=True)
    if total_missing > 0:
        base = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False, use_kernels=True
        )
        base.eval()
        for k in (0, 1, 2, 3):
            items = missing_by_k[k]
            if not items:
                continue
            pm = None
            active_model = base if k == 0 else PeftModel.from_pretrained(base, str(ADAPTER_PATHS[k]))
            if k != 0:
                pm = active_model
            active_model.eval()
            for idx, (sname, row) in enumerate(items, start=1):
                mnt = 512 if sname in {"ifeval_200", "mmlu_pro_140"} else 256
                res_one = _eval_rows_with_model(active_model, tokenizer, [row], model_id, max_new_tokens=mnt)
                rid = str(row["id"])
                pred_maps[(k, sname)][rid] = res_one[rid]
                if idx % 10 == 0 or idx == len(items):
                    print(f"  [MisrouteFill] k={k}: {idx}/{len(items)} done", flush=True)
            if pm is not None:
                base = pm.unload()
                del pm, active_model
            gc.collect()
            torch.cuda.empty_cache()
        del base
        gc.collect()
        torch.cuda.empty_cache()

    def _summarize_router(name: str, preds: np.ndarray, lat_s: list[float]) -> dict[str, Any]:
        route_acc = float(np.mean(preds == y_test))
        ood_mask = y_test == 0
        id_mask = y_test > 0
        e2e_hits: list[int] = []
        per_slice: dict[str, Any] = {}
        for sname in TEST_SLICES:
            idxs = [i for i, sn in enumerate(test_slice_names) if sn == sname]
            shits = [pred_maps[(int(preds[i]), sname)][str(test_rows[i]["id"])] for i in idxs]
            sk0 = sum(1 for i in idxs if int(preds[i]) == 0)
            s_exact = sum(1 for i in idxs if int(preds[i]) == int(y_test[i]))
            e2e_hits.extend(shits)
            per_slice[sname] = {
                "n": len(idxs),
                "e2e_passed": sum(shits),
                "e2e_acc": round(sum(shits) / max(len(idxs), 1), 4),
                "route_match_acc": round(s_exact / max(len(idxs), 1), 4),
                "k0_abstention_rate": round(sk0 / max(len(idxs), 1), 4),
            }
        return {
            "name": name,
            "route_accuracy_overall": round(route_acc, 4),
            "k0_abstention_on_ood": round(float(np.mean(preds[ood_mask] == 0)), 4),
            "k0_abstention_on_in_domain": round(float(np.mean(preds[id_mask] == 0)), 4),
            "e2e_passed": sum(e2e_hits),
            "e2e_total": len(e2e_hits),
            "e2e_accuracy": round(sum(e2e_hits) / max(len(e2e_hits), 1), 4),
            "missing_pairs_filled_on_gpu": total_missing,
            "cpu_latency": _percentile_ms(lat_s),
            "per_slice": per_slice,
        }

    # Oracle B4 (always picks true domain k, 0 on OOD)
    oracle_hits = [
        pred_maps[(int(y_test[i]), test_slice_names[i])][str(test_rows[i]["id"])]
        for i in range(len(test_rows))
    ]

    r1_summary = _summarize_router("R1_Domain_TFIDF_LogReg", r1_preds, r1_lat)
    r1_summary["d_route_5fold_cv_mean"] = round(float(r1_cv_scores.mean()), 4)
    r1_summary["d_route_5fold_cv_std"] = round(float(r1_cv_scores.std()), 4)

    r2_summary = _summarize_router("R2_DomainGated_Utility_tau025", r2_preds, r2_lat)
    r2_summary["d_route_cal_k_star_dist"] = k_star_dist
    r2_summary["per_domain_net_gain_cal"] = domain_net_gain
    tau_sweep: list[dict[str, Any]] = []
    for tau in (0.0, 0.15, 0.25, 0.35, 0.50):
        tp = _predict_r2(x_test, r1_preds, tau=tau)
        hits = []
        missing_tau = 0
        for i, (kh, row, sname) in enumerate(zip(tp, test_rows, test_slice_names)):
            rid = str(row["id"])
            val = pred_maps[(int(kh), sname)].get(rid)
            if val is None:
                missing_tau += 1
                val = pred_maps[(0, sname)].get(rid, 0)
            hits.append(val)
        tau_sweep.append(
            {
                "tau": tau,
                "k0_abstention_on_ood": round(float(np.mean(tp[y_test == 0] == 0)), 4),
                "k0_abstention_on_in_domain": round(float(np.mean(tp[y_test > 0] == 0)), 4),
                "e2e_accuracy": round(sum(hits) / max(len(hits), 1), 4),
                "e2e_passed": sum(hits),
                "missing_fallback_to_base": missing_tau,
            }
        )
    r2_summary["tau_sweep"] = tau_sweep

    swap_bench = benchmark_hot_swap(model_id=model_id, n_iters=15)

    report: dict[str, Any] = {
        "model_id": model_id,
        "seed": seed,
        "d_route_size": len(d_route),
        "d_route_cal_size": len(cal_rows),
        "test_total": len(test_rows),
        "oracle_b4_e2e_passed": sum(oracle_hits),
        "oracle_b4_e2e_accuracy": round(sum(oracle_hits) / max(len(oracle_hits), 1), 4),
        "r1_domain_router": r1_summary,
        "r2_utility_router": r2_summary,
        "hot_swap_latency_benchmark": swap_bench,
    }
    save_run_log(out_path, report)
    print(f"[Router] Saved Stage 1B report to {out_path}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1B R1/R2 routers + hot-swap benchmark.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--cal-per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results/stage1b_router_summary.json"))
    args = parser.parse_args()
    run_stage1b(model_id=args.model, cal_per_class=args.cal_per_class, seed=args.seed, out_path=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
