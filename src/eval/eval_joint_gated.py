"""Evaluator for Level 3 Joint Gated LoRA on 1,626 test queries + mixed_b."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str((Path.cwd() / "models" / "hf_cache").resolve())
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.adapters.train_joint_gated_lora import JointPromptGate
from src.data.schemas import read_jsonl
from src.eval.run_eval import MAX_BATCH_CHARS, _format_prompt, _grade_sample
from src.eval.stats_report import mcnemar_exact, wilson_ci
from src.profiling.resources import save_run_log
from src.router.neural_routers import EMB_CACHE_DIR, train_mlp_gate
from src.router.router_exp import PREDS_ROOT, TEST_SLICES, _load_saved_pred_map, load_d_route


def _extract_mixed_b_hidden(model_id: str, mixed_rows: list[dict[str, Any]]) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
        use_kernels=True,
        local_files_only=True,
    )
    model.eval()
    backbone = model.model
    out_list: list[np.ndarray] = []
    for i in range(0, len(mixed_rows), 4):
        chunk = mixed_rows[i : i + 4]
        prompts = []
        for r in chunk:
            msgs = [{"role": "user", "content": str(r.get("prompt", ""))}]
            try:
                prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            except TypeError:
                prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        inp = tok(prompts, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            hs = backbone(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"], use_cache=False).last_hidden_state.float()
            mask = inp["attention_mask"].unsqueeze(-1).float()
            hm = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            hm = F.normalize(hm, p=2, dim=-1).cpu().numpy()
        out_list.append(hm)
        del inp, hs
    del backbone, model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(out_list, axis=0).astype(np.float32)


def _eval_expert_batch(
    model_id: str,
    adapter_dir: Path,
    tasks: list[tuple[str, dict[str, Any], int]],
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    """Run batched generation with one active expert over assigned (slice_name, row, max_new_tokens)."""
    if not tasks:
        return []
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
        use_kernels=True,
        local_files_only=True,
    )
    pm = PeftModel.from_pretrained(base, str(adapter_dir))
    pm.eval()

    # Group by max_new_tokens and sort by prompt length to reduce padding overhead
    by_mnt: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    for sname, row, mnt in tasks:
        by_mnt.setdefault(mnt, []).append((sname, row))

    recs: list[dict[str, Any]] = []
    for mnt, items in sorted(by_mnt.items()):
        items.sort(key=lambda x: len(str(x[1].get("prompt", ""))))
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            max_len = max(len(str(r.get("prompt", ""))) for _, r in batch)
            sub_bs = max(1, min(len(batch), MAX_BATCH_CHARS // max(1, max_len))) if len(batch) > 1 else 1
            for s0 in range(0, len(batch), sub_bs):
                sub = batch[s0 : s0 + sub_bs]
                prompts = [
                    _format_prompt(tok, str(r.get("system_prompt", "")), str(r["prompt"]), enable_thinking=False)
                    for _, r in sub
                ]
                inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to("cuda:0")
                in_len = inp["input_ids"].shape[1]
                with torch.inference_mode():
                    outs = pm.generate(
                        **inp,
                        max_new_tokens=mnt,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                for idx, (sname, row) in enumerate(sub):
                    gen_ids = outs[idx, in_len:]
                    non_pad = int((gen_ids != tok.pad_token_id).sum().item())
                    pred_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
                    grade = _grade_sample(sname, row, pred_text, model_name=model_id)
                    recs.append(
                        {
                            "slice": sname,
                            "id": str(row["id"]),
                            "passed": int(grade["passed"]),
                            "gen_tokens": non_pad,
                            "think_tag": int("<think>" in pred_text),
                            "pred_text": pred_text,
                        }
                    )
                del inp, outs
                if sub_bs < len(batch) or max_len > 3500:
                    torch.cuda.empty_cache()
        print(f"  [Eval:{adapter_dir.name}] mnt={mnt}: done {len(items)} items", flush=True)

    del pm, base, tok
    gc.collect()
    torch.cuda.empty_cache()
    return recs


def _mcnemar_pair(name_a: str, hits_a: list[int], name_b: str, hits_b: list[int]) -> dict[str, Any]:
    a_only = sum(1 for a, b in zip(hits_a, hits_b) if a == 1 and b == 0)
    b_only = sum(1 for a, b in zip(hits_a, hits_b) if a == 0 and b == 1)
    p = mcnemar_exact(a_only, b_only)
    n = len(hits_a)
    ka, kb = sum(hits_a), sum(hits_b)
    return {
        "a": name_a,
        "b": name_b,
        "n": n,
        "acc_a": round(ka / n, 4),
        "acc_b": round(kb / n, 4),
        "diff_pp": round((ka - kb) / n * 100.0, 2),
        "a_only": a_only,
        "b_only": b_only,
        "mcnemar_p": round(p, 6),
        "significant_05": bool(p < 0.05),
    }


def evaluate_joint_gated(
    checkpoint_dir: Path = Path("checkpoints/aloca_4b_joint_moe_s42"),
    run_id: str = "l3_joint_moe_qwen35_4b_bf16",
    model_id: str = "Qwen/Qwen3.5-4B",
    batch_size: int = 4,
    out_path: Path = Path("results/l3_joint_moe_qwen35_4b_bf16_summary.json"),
) -> dict[str, Any]:
    """Evaluate Level 3 Joint Gated LoRA on 1,626 main test queries + mixed_b (120)."""
    gate_ckpt = torch.load(checkpoint_dir / "gate.pt", map_location="cpu", weights_only=True)
    num_experts = int(gate_ckpt["num_experts"])
    gate = JointPromptGate(
        in_dim=int(gate_ckpt["in_dim"]),
        hidden_dim=int(gate_ckpt["hidden_dim"]),
        num_experts=num_experts,
    )
    gate.load_state_dict(gate_ckpt["state_dict"])
    gate.eval()
    bias = gate_ckpt["router_bias"].float()

    # Load cached hidden states for D_route and 1,626 test queries
    cache = np.load(EMB_CACHE_DIR / "qwen35_4b_hidden.npz")
    route_h = cache["route_h_mean"].astype(np.float32)
    test_h = cache["test_h_mean"].astype(np.float32)

    d_route = load_d_route(seed=42, max_per_class=1000)
    y_route_ood = np.array([1 if int(r["route_label"]) > 0 else 0 for r in d_route], dtype=int)
    ood_gate = train_mlp_gate(route_h, y_route_ood, hidden_dim=128, num_classes=2, epochs=25, seed=42)
    ood_gate.eval()

    # Rebuild ordered 1,626 test list matching neural_routers.py
    test_rows: list[dict[str, Any]] = []
    test_slices: list[str] = []
    test_y: list[int] = []
    for sname, (lbl, path, _) in TEST_SLICES.items():
        for r in read_jsonl(path):
            test_rows.append(r)
            test_slices.append(sname)
            test_y.append(lbl)

    mixed_rows = read_jsonl(Path("data/processed/mixed/mixed_b.jsonl"))
    mixed_h = _extract_mixed_b_hidden(model_id, mixed_rows)

    with torch.no_grad():
        logits_test = gate(torch.tensor(test_h, dtype=torch.float32))
        assign_raw = torch.argmax(logits_test, dim=-1).numpy()
        assign_bias = torch.argmax(logits_test + bias, dim=-1).numpy()
        is_id_prob = F.softmax(ood_gate(torch.tensor(test_h, dtype=torch.float32)), dim=-1)[:, 1].numpy()
        is_id = is_id_prob >= 0.5

        logits_mix = gate(torch.tensor(mixed_h, dtype=torch.float32))
        assign_mix = torch.argmax(logits_mix, dim=-1).numpy()

    def _spec_matrix(slices_list: list[str], assigns: np.ndarray) -> dict[str, dict[str, int]]:
        mat: dict[str, dict[str, int]] = {}
        for s in sorted(set(slices_list)):
            c = Counter(int(a) for sn, a in zip(slices_list, assigns) if sn == s)
            mat[s] = {f"exp_{k}": int(c.get(k, 0)) for k in range(num_experts)}
        return mat

    spec_raw = _spec_matrix(test_slices, assign_raw)
    spec_bias = _spec_matrix(test_slices, assign_bias)
    spec_raw["mixed_b"] = {f"exp_{k}": int((assign_mix == k).sum()) for k in range(num_experts)}
    print("[L3] Discovered specialization matrix (raw logits):", json.dumps(spec_raw), flush=True)

    # Resumable per-slice prediction cache
    pred_dir = PREDS_ROOT / run_id
    pred_dir.mkdir(parents=True, exist_ok=True)
    done_map: dict[tuple[str, str], dict[str, Any]] = {}
    for sname in (*TEST_SLICES.keys(), "mixed_b"):
        p = pred_dir / f"{sname}.jsonl"
        if p.exists():
            for r in read_jsonl(p):
                done_map[(sname, str(r["id"]))] = r

    # Group missing evaluations by assigned expert (raw gate logits)
    tasks_by_exp: dict[int, list[tuple[str, dict[str, Any], int]]] = {k: [] for k in range(num_experts)}
    for row, sname, k_hat in zip(test_rows, test_slices, assign_raw):
        if (sname, str(row["id"])) not in done_map:
            tasks_by_exp[int(k_hat)].append((sname, row, TEST_SLICES[sname][2]))
    for row, k_hat in zip(mixed_rows, assign_mix):
        if ("mixed_b", str(row["id"])) not in done_map:
            tasks_by_exp[int(k_hat)].append(("mixed_b", row, 256))

    for k in range(num_experts):
        if not tasks_by_exp[k]:
            continue
        print(f"[L3] Running exp_{k} on {len(tasks_by_exp[k])} assigned queries...", flush=True)
        recs = _eval_expert_batch(model_id, checkpoint_dir / f"exp_{k}", tasks_by_exp[k], batch_size=batch_size)
        for rec in recs:
            done_map[(rec["slice"], rec["id"])] = rec
            p = pred_dir / f"{rec['slice']}.jsonl"
            with p.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "id": rec["id"],
                            "passed": rec["passed"],
                            "gen_tokens": rec["gen_tokens"],
                            "think_tag": rec["think_tag"],
                            "expert": f"exp_{k}",
                            "pred_text": rec["pred_text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    # Summarize L3_Joint_Closed and L3_Joint_OOD (k=0 uses saved B0)
    b0_maps = {sn: _load_saved_pred_map("b0_qwen35_4b_bf16", sn) for sn in TEST_SLICES}
    hits_closed: list[int] = []
    hits_ood: list[int] = []
    think_tags = 0
    slice_summary_closed: dict[str, Any] = {}
    slice_summary_ood: dict[str, Any] = {}

    for sname in TEST_SLICES:
        idxs = [i for i, sn in enumerate(test_slices) if sn == sname]
        hc = [int(done_map[(sname, str(test_rows[i]["id"]))]["passed"]) for i in idxs]
        think_tags += sum(int(done_map[(sname, str(test_rows[i]["id"]))].get("think_tag", 0)) for i in idxs)
        ho = [
            int(done_map[(sname, str(test_rows[i]["id"]))]["passed"])
            if bool(is_id[i])
            else int(b0_maps[sname][str(test_rows[i]["id"])])
            for i in idxs
        ]
        k0_rate = sum(1 for i in idxs if not bool(is_id[i])) / max(len(idxs), 1)
        hits_closed.extend(hc)
        hits_ood.extend(ho)
        slice_summary_closed[sname] = {"n": len(idxs), "passed": sum(hc), "acc": round(sum(hc) / len(idxs), 4)}
        slice_summary_ood[sname] = {
            "n": len(idxs),
            "passed": sum(ho),
            "acc": round(sum(ho) / len(idxs), 4),
            "k0_abstention_rate": round(k0_rate, 4),
        }

    mix_hits = [int(done_map[("mixed_b", str(r["id"]))]["passed"]) for r in mixed_rows]
    think_tags += sum(int(done_map[("mixed_b", str(r["id"]))].get("think_tag", 0)) for r in mixed_rows)

    # Pairwise McNemar against all other levels on exact 1,626 rows
    def _load_vec(run_name: str, fallback_file: str | None = None) -> list[int]:
        if fallback_file:
            m = {str(r["id"]): int(r["passed"]) for r in read_jsonl(PREDS_ROOT / run_name / fallback_file)}
            return [int(m[str(r["id"])]) for r in test_rows]
        maps = {sn: _load_saved_pred_map(run_name, sn) for sn in TEST_SLICES}
        return [int(maps[sn][str(r["id"])]) for r, sn in zip(test_rows, test_slices)]

    hits_b0 = _load_vec("b0_qwen35_4b_bf16")
    hits_b5 = _load_vec("b5_qwen35_9b_4bit")
    hits_b1_3dom = _load_vec("b1_univ3_r16_qwen35_4b_bf16")
    hits_r2a = _load_vec("r_2a_mlp", fallback_file="all_1626.jsonl")
    oracle_maps = {
        1: _load_saved_pred_map("b4_sql_qwen35_4b_bf16", "bird_dev_330"),
        2: _load_saved_pred_map("b4_tools_qwen35_4b_bf16", "bfcl_single_turn_strat"),
        3: _load_saved_pred_map("b4_biomed_qwen35_4b_bf16", "biomed_mcqa_400"),
        0: {**b0_maps["ifeval_200"], **b0_maps["mmlu_pro_140"]},
    }
    hits_oracle = [int(oracle_maps[yt][str(r["id"])]) for r, yt in zip(test_rows, test_y)]

    c_lo, c_hi = wilson_ci(sum(hits_closed), len(hits_closed))
    o_lo, o_hi = wilson_ci(sum(hits_ood), len(hits_ood))

    report: dict[str, Any] = {
        "run_id": run_id,
        "checkpoint_dir": str(checkpoint_dir),
        "test_total": len(test_rows),
        "think_tag_count": think_tags,
        "specialization_matrix_raw": spec_raw,
        "specialization_matrix_with_bias": spec_bias,
        "mixed_b": {"n": len(mixed_rows), "passed": sum(mix_hits), "acc": round(sum(mix_hits) / len(mixed_rows), 4)},
        "l3_joint_closed": {
            "passed": sum(hits_closed),
            "total": len(hits_closed),
            "accuracy": round(sum(hits_closed) / len(hits_closed), 4),
            "ci95": [round(c_lo, 4), round(c_hi, 4)],
            "per_slice": slice_summary_closed,
        },
        "l3_joint_ood": {
            "passed": sum(hits_ood),
            "total": len(hits_ood),
            "accuracy": round(sum(hits_ood) / len(hits_ood), 4),
            "ci95": [round(o_lo, 4), round(o_hi, 4)],
            "per_slice": slice_summary_ood,
        },
        "mcnemar_comparisons": [
            _mcnemar_pair("L3_Joint_Closed", hits_closed, "B0_4B", hits_b0),
            _mcnemar_pair("L3_Joint_Closed", hits_closed, "B5_9B_4bit", hits_b5),
            _mcnemar_pair("L3_Joint_Closed", hits_closed, "B1_3dom", hits_b1_3dom),
            _mcnemar_pair("L3_Joint_Closed", hits_closed, "R_2A_MLP_tau0", hits_r2a),
            _mcnemar_pair("L3_Joint_Closed", hits_closed, "Oracle_B4", hits_oracle),
            _mcnemar_pair("L3_Joint_OOD", hits_ood, "B0_4B", hits_b0),
            _mcnemar_pair("L3_Joint_OOD", hits_ood, "B5_9B_4bit", hits_b5),
            _mcnemar_pair("L3_Joint_OOD", hits_ood, "B1_3dom", hits_b1_3dom),
            _mcnemar_pair("L3_Joint_OOD", hits_ood, "R_2A_MLP_tau0", hits_r2a),
            _mcnemar_pair("L3_Joint_OOD", hits_ood, "Oracle_B4", hits_oracle),
        ],
    }
    save_run_log(out_path, report)
    print(f"[L3] Saved evaluation summary to {out_path}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Level 3 Joint Gated LoRA.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/aloca_4b_joint_moe_s42"))
    parser.add_argument("--run-id", type=str, default="l3_joint_moe_qwen35_4b_bf16")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/l3_joint_moe_qwen35_4b_bf16_summary.json"))
    args = parser.parse_args()
    evaluate_joint_gated(
        checkpoint_dir=args.checkpoint_dir,
        run_id=args.run_id,
        model_id=args.model,
        batch_size=args.batch_size,
        out_path=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
