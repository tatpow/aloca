"""Stage 1B Neural Routers: Level 2A (Qwen3.5-4B Hidden-State MLP & ProtoCos) and Level 2B (BGE-small)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str((Path.cwd() / "models" / "hf_cache").resolve())

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from src.data.schemas import read_jsonl
from src.eval.stats_report import mcnemar_exact, wilson_ci
from src.profiling.resources import save_run_log
from src.router.router_exp import (
    ADAPTER_PATHS,
    PREDS_ROOT,
    TEST_SLICES,
    _eval_rows_with_model,
    _load_saved_pred_map,
    _percentile_ms,
    load_d_route,
)

EMB_CACHE_DIR = PREDS_ROOT / "router_emb"
MISROUTE_CACHE_PATH = PREDS_ROOT / "router_misroute_cache.json"
BGE_MODEL_ID = "BAAI/bge-small-en-v1.5"
QWEN_MODEL_ID = "Qwen/Qwen3.5-4B"


class MLPGate(nn.Module):
    """Compact 2-layer MLP routing gate over prompt embeddings/hidden states."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, num_classes: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_module_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def train_mlp_gate(
    x_train: np.ndarray,
    y_train: np.ndarray,
    hidden_dim: int = 256,
    num_classes: int = 4,
    epochs: int = 25,
    lr: float = 1e-3,
    batch_size: int = 64,
    seed: int = 42,
) -> MLPGate:
    """Train MLPGate on CPU from precomputed L2-normalized features."""
    torch.manual_seed(seed)
    gate = MLPGate(in_dim=int(x_train.shape[1]), hidden_dim=hidden_dim, num_classes=num_classes)
    gate.train()
    ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=1e-2)

    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(gate(xb), yb)
            loss.backward()
            opt.step()

    gate.eval()
    return gate


def predict_mlp_with_abstention(
    gate: MLPGate,
    x: np.ndarray,
    tau_prob: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict routing labels with explicit k=0 abstention when top-1 confidence < tau_prob."""
    gate.eval()
    with torch.no_grad():
        logits = gate(torch.tensor(x, dtype=torch.float32))
        probs = F.softmax(logits, dim=-1).numpy()
    top_k = np.argmax(probs, axis=-1)
    top_p = probs[np.arange(len(probs)), top_k]
    preds = top_k.copy()
    if tau_prob > 0.0:
        abstain = (preds > 0) & (top_p < tau_prob)
        preds[abstain] = 0
    return preds.astype(int), top_p.astype(np.float32)


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


class PrototypeCosineRouter:
    """Open-set prototype cosine router over in-domain skills {1..K} with calibrated k=0 threshold."""

    def __init__(self, gamma: float | None = None) -> None:
        self.centroids: dict[int, np.ndarray] = {}
        self.gamma: float = 0.5 if gamma is None else float(gamma)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "PrototypeCosineRouter":
        xn = _l2_normalize(x_train.astype(np.float32))
        self.centroids = {}
        for k in sorted(int(c) for c in set(y_train) if int(c) > 0):
            mask = y_train == k
            c_vec = xn[mask].mean(axis=0)
            self.centroids[k] = _l2_normalize(c_vec[None, :])[0]

        # Calibrate gamma strictly on D_route (y==0 vs y>0) maximizing balanced open-set accuracy
        _, max_sims = self.score(xn)
        is_ood = y_train == 0
        if np.any(is_ood) and np.any(~is_ood):
            best_g = 0.5
            best_bal = -1.0
            for g in np.linspace(0.05, 0.95, 91):
                ood_acc = float(np.mean(max_sims[is_ood] < g))
                id_acc = float(np.mean(max_sims[~is_ood] >= g))
                bal = 0.5 * (ood_acc + id_acc)
                if bal > best_bal:
                    best_bal = bal
                    best_g = float(g)
            self.gamma = round(best_g, 4)
        return self

    def score(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xn = _l2_normalize(x.astype(np.float32))
        ks = sorted(self.centroids.keys())
        mat = np.stack([self.centroids[k] for k in ks], axis=0)
        sims = xn @ mat.T
        best_idx = np.argmax(sims, axis=-1)
        best_k = np.array([ks[i] for i in best_idx], dtype=int)
        best_sim = sims[np.arange(len(sims)), best_idx]
        return best_k, best_sim.astype(np.float32)

    def predict(self, x: np.ndarray, gamma: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        thr = self.gamma if gamma is None else float(gamma)
        best_k, best_sim = self.score(x)
        preds = np.where(best_sim >= thr, best_k, 0).astype(int)
        return preds, best_sim


def _load_test_bench() -> tuple[list[dict[str, Any]], np.ndarray, list[str]]:
    test_rows: list[dict[str, Any]] = []
    test_labels: list[int] = []
    test_slices: list[str] = []
    for sname, (lbl, path, _) in TEST_SLICES.items():
        for r in read_jsonl(path):
            test_rows.append(r)
            test_labels.append(lbl)
            test_slices.append(sname)
    return test_rows, np.array(test_labels, dtype=int), test_slices


def extract_or_load_bge_features(
    route_texts: list[str],
    test_texts: list[str],
    cache_path: Path = EMB_CACHE_DIR / "bge_small_en_v15.npz",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract (or load cached) L2-normalized CLS embeddings from BAAI/bge-small-en-v1.5."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = cache_path.with_suffix(".meta.json")
    if cache_path.exists() and meta_path.exists():
        data = np.load(cache_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(data["route_emb"]) == len(route_texts) and len(data["test_emb"]) == len(test_texts):
            print(f"[2B] Loaded cached BGE-small embeddings from {cache_path}", flush=True)
            return data["route_emb"].astype(np.float32), data["test_emb"].astype(np.float32), meta

    print(f"[2B] Downloading/loading {BGE_MODEL_ID}...", flush=True)
    tok = AutoTokenizer.from_pretrained(BGE_MODEL_ID)
    enc = AutoModel.from_pretrained(BGE_MODEL_ID)
    param_count = count_module_params(enc)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    enc.to(device).eval()

    def _encode_batch(texts: list[str], bs: int = 64) -> np.ndarray:
        embs: list[np.ndarray] = []
        for i in range(0, len(texts), bs):
            chunk = texts[i : i + bs]
            inp = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.inference_mode():
                out = enc(**inp)
                cls = F.normalize(out.last_hidden_state[:, 0, :].float(), p=2, dim=-1)
            embs.append(cls.cpu().numpy())
        return np.concatenate(embs, axis=0).astype(np.float32)

    t0 = time.perf_counter()
    route_emb = _encode_batch(route_texts)
    test_emb = _encode_batch(test_texts)
    enc_s = round(time.perf_counter() - t0, 2)

    # Benchmark true single-query CPU latency (0 MiB GPU VRAM)
    enc.to("cpu").eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cpu_lat: list[float] = []
    for txt in test_texts[:100]:
        ts = time.perf_counter()
        inp = tok([txt], padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            out = enc(**inp)
            _ = F.normalize(out.last_hidden_state[:, 0, :].float(), p=2, dim=-1)
        cpu_lat.append(time.perf_counter() - ts)

    meta = {
        "encoder_model": BGE_MODEL_ID,
        "encoder_params": param_count,
        "encoder_dim": int(route_emb.shape[1]),
        "encoder_fp32_mb": round(param_count * 4 / (1024**2), 2),
        "extract_time_s": enc_s,
        "single_query_cpu_latency": _percentile_ms(cpu_lat),
    }
    np.savez_compressed(cache_path, route_emb=route_emb.astype(np.float16), test_emb=test_emb.astype(np.float16))
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[2B] Extracted BGE-small ({meta['encoder_dim']}d) in {enc_s}s | CPU p50={meta['single_query_cpu_latency']['p50_ms']}ms", flush=True)

    del enc, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return route_emb, test_emb, meta


def extract_or_load_qwen_hidden_states(
    route_texts: list[str],
    test_texts: list[str],
    cache_path: Path = EMB_CACHE_DIR / "qwen35_4b_hidden.npz",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract (or load cached) Qwen3.5-4B hidden states using ONLY user prompt (no system_prompt)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = cache_path.with_suffix(".meta.json")
    if cache_path.exists() and meta_path.exists():
        data = np.load(cache_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(data["route_h_mean"]) == len(route_texts) and len(data["test_h_mean"]) == len(test_texts):
            print(f"[2A] Loaded cached Qwen3.5-4B hidden states from {cache_path}", flush=True)
            feats = {k: data[k].astype(np.float32) for k in ("route_h_mean", "route_h_last", "test_h_mean", "test_h_last")}
            return feats, meta

    print(f"[2A] Loading local {QWEN_MODEL_ID} (bf16, local_files_only=True)...", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID, trust_remote_code=False, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
        use_kernels=True,
        local_files_only=True,
    )
    model.eval()
    backbone = model.model

    def _fmt(user_prompt: str) -> str:
        msgs = [{"role": "user", "content": user_prompt}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _extract_list(texts: list[str], label: str, bs: int = 8) -> tuple[np.ndarray, np.ndarray]:
        n = len(texts)
        order = sorted(range(n), key=lambda i: len(texts[i]))
        h_mean_out: np.ndarray | None = None
        h_last_out: np.ndarray | None = None
        done = 0
        for start in range(0, n, bs):
            idxs = order[start : start + bs]
            prompts = [_fmt(texts[i]) for i in idxs]
            inp = tok(prompts, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                out = backbone(
                    input_ids=inp["input_ids"],
                    attention_mask=inp["attention_mask"],
                    use_cache=False,
                )
                hs = out.last_hidden_state.float()
                mask = inp["attention_mask"].unsqueeze(-1).float()
                hm = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                hl = hs[:, -1, :]  # left-padded, so index -1 is always the last real token
                hm = F.normalize(hm, p=2, dim=-1).cpu().numpy()
                hl = F.normalize(hl, p=2, dim=-1).cpu().numpy()
            if h_mean_out is None:
                dim = int(hm.shape[1])
                h_mean_out = np.zeros((n, dim), dtype=np.float16)
                h_last_out = np.zeros((n, dim), dtype=np.float16)
            for row_i, orig_i in enumerate(idxs):
                h_mean_out[orig_i] = hm[row_i].astype(np.float16)
                h_last_out[orig_i] = hl[row_i].astype(np.float16)
            del inp, out, hs
            done += len(idxs)
            if done % 500 == 0 or done == n:
                print(f"  [2A:{label}] {done}/{n}", flush=True)
        torch.cuda.empty_cache()
        assert h_mean_out is not None and h_last_out is not None
        return h_mean_out, h_last_out

    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    r_mean, r_last = _extract_list(route_texts, "route", bs=8)
    t_mean, t_last = _extract_list(test_texts, "test", bs=8)
    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

    meta = {
        "model_id": QWEN_MODEL_ID,
        "hidden_dim": int(r_mean.shape[1]),
        "max_length": 512,
        "system_prompt_used": False,
        "extract_time_s": elapsed_s,
        "peak_torch_allocated_mb": peak_alloc,
    }
    np.savez_compressed(
        cache_path,
        route_h_mean=r_mean,
        route_h_last=r_last,
        test_h_mean=t_mean,
        test_h_last=t_last,
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[2A] Extracted Qwen3.5-4B hidden states ({meta['hidden_dim']}d) in {elapsed_s}s | peak={peak_alloc} MiB", flush=True)

    del backbone, model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "route_h_mean": r_mean.astype(np.float32),
        "route_h_last": r_last.astype(np.float32),
        "test_h_mean": t_mean.astype(np.float32),
        "test_h_last": t_last.astype(np.float32),
    }, meta


def _cv_mlp_accuracy(x: np.ndarray, y: np.ndarray, hidden_dim: int, seed: int = 42) -> tuple[float, float]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores: list[float] = []
    for fold, (tr, va) in enumerate(skf.split(x, y)):
        gate = train_mlp_gate(x[tr], y[tr], hidden_dim=hidden_dim, seed=seed + fold)
        preds, _ = predict_mlp_with_abstention(gate, x[va], tau_prob=0.0)
        scores.append(float(np.mean(preds == y[va])))
    return float(np.mean(scores)), float(np.std(scores))


def _bench_gate_cpu_latency(gate: MLPGate, x_sample: np.ndarray, n: int = 100) -> dict[str, float]:
    gate.eval()
    lats: list[float] = []
    with torch.no_grad():
        for i in range(min(n, len(x_sample))):
            xt = torch.tensor(x_sample[i : i + 1], dtype=torch.float32)
            t0 = time.perf_counter()
            _ = gate(xt)
            lats.append(time.perf_counter() - t0)
    return _percentile_ms(lats)


def _save_e2e_jsonl(run_name: str, test_rows: list[dict[str, Any]], hits: list[int], preds: np.ndarray) -> None:
    out_dir = PREDS_ROOT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "all_1626.jsonl"
    with out_file.open("w", encoding="utf-8") as fh:
        for row, h, p in zip(test_rows, hits, preds):
            fh.write(json.dumps({"id": str(row["id"]), "passed": int(h), "routed_k": int(p)}) + "\n")


def _summarize_preds(
    name: str,
    preds: np.ndarray,
    y_test: np.ndarray,
    test_rows: list[dict[str, Any]],
    test_slices: list[str],
    pred_maps: dict[tuple[int, str], dict[str, int]],
) -> tuple[dict[str, Any], list[int]]:
    ood_mask = y_test == 0
    id_mask = y_test > 0
    hits: list[int] = []
    per_slice: dict[str, Any] = {}
    for sname in TEST_SLICES:
        idxs = [i for i, sn in enumerate(test_slices) if sn == sname]
        shits = [int(pred_maps[(int(preds[i]), sname)].get(str(test_rows[i]["id"]), 0)) for i in idxs]
        s_k0 = sum(1 for i in idxs if int(preds[i]) == 0)
        s_match = sum(1 for i in idxs if int(preds[i]) == int(y_test[i]))
        hits.extend(shits)
        per_slice[sname] = {
            "n": len(idxs),
            "e2e_passed": sum(shits),
            "e2e_acc": round(sum(shits) / max(len(idxs), 1), 4),
            "route_match_acc": round(s_match / max(len(idxs), 1), 4),
            "k0_abstention_rate": round(s_k0 / max(len(idxs), 1), 4),
        }
    n = len(hits)
    k = sum(hits)
    lo, hi = wilson_ci(k, n)
    return (
        {
            "name": name,
            "route_accuracy_overall": round(float(np.mean(preds == y_test)), 4),
            "k0_abstention_on_ood": round(float(np.mean(preds[ood_mask] == 0)), 4),
            "k0_abstention_on_in_domain": round(float(np.mean(preds[id_mask] == 0)), 4),
            "e2e_passed": k,
            "e2e_total": n,
            "e2e_accuracy": round(k / max(n, 1), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "per_slice": per_slice,
        },
        hits,
    )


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


def run_neural_routers(
    seed: int = 42,
    out_path: Path = Path("results/stage1b_neural_routers_summary.json"),
) -> dict[str, Any]:
    """Run Level 2A (Hidden-State MLP & ProtoCos) and Level 2B (BGE-small MLP & ProtoCos)."""
    d_route = load_d_route(seed=seed, max_per_class=1000)
    route_texts = [str(r.get("prompt", "")) for r in d_route]
    y_route = np.array([int(r["route_label"]) for r in d_route], dtype=int)
    test_rows, y_test, test_slices = _load_test_bench()
    test_texts = [str(r.get("prompt", "")) for r in test_rows]
    print(f"[NeuralRouters] D_route={len(d_route)} | test={len(test_rows)} (prompt-only, NO system_prompt)", flush=True)

    # 1. Extract / load Level 2B (BGE-small) and Level 2A (Qwen3.5-4B hidden states)
    bge_route, bge_test, bge_meta = extract_or_load_bge_features(route_texts, test_texts)
    qwen_feats, qwen_meta = extract_or_load_qwen_hidden_states(route_texts, test_texts)

    # 2. Level 2A: Compare h_mean vs h_last via 5-fold CV on D_route
    cv_mean, std_mean = _cv_mlp_accuracy(qwen_feats["route_h_mean"], y_route, hidden_dim=256, seed=seed)
    cv_last, std_last = _cv_mlp_accuracy(qwen_feats["route_h_last"], y_route, hidden_dim=256, seed=seed)
    best_pool = "h_mean" if cv_mean >= cv_last else "h_last"
    print(f"[2A] 5-fold CV: h_mean={cv_mean*100:.2f}% | h_last={cv_last*100:.2f}% -> winner={best_pool}", flush=True)

    xr_2a = qwen_feats[f"route_{best_pool}"]
    xt_2a = qwen_feats[f"test_{best_pool}"]
    gate_2a = train_mlp_gate(xr_2a, y_route, hidden_dim=256, seed=seed)
    gate_2a_params = count_module_params(gate_2a)
    gate_2a_lat = _bench_gate_cpu_latency(gate_2a, xt_2a)
    preds_2a_t0, _ = predict_mlp_with_abstention(gate_2a, xt_2a, tau_prob=0.0)
    preds_2a_t70, _ = predict_mlp_with_abstention(gate_2a, xt_2a, tau_prob=0.70)
    preds_2a_t85, _ = predict_mlp_with_abstention(gate_2a, xt_2a, tau_prob=0.85)
    preds_2a_t95, _ = predict_mlp_with_abstention(gate_2a, xt_2a, tau_prob=0.95)

    proto_2a = PrototypeCosineRouter().fit(qwen_feats["route_h_mean"], y_route)
    preds_2a_proto, sims_2a_proto = proto_2a.predict(qwen_feats["test_h_mean"])
    print(f"[2A] ProtoCos calibrated gamma={proto_2a.gamma}", flush=True)

    # 3. Level 2B: BGE-small MLP & ProtoCos
    cv_2b, std_2b = _cv_mlp_accuracy(bge_route, y_route, hidden_dim=128, seed=seed)
    gate_2b = train_mlp_gate(bge_route, y_route, hidden_dim=128, seed=seed)
    gate_2b_params = count_module_params(gate_2b)
    gate_2b_lat = _bench_gate_cpu_latency(gate_2b, bge_test)
    preds_2b_t0, _ = predict_mlp_with_abstention(gate_2b, bge_test, tau_prob=0.0)
    preds_2b_t70, _ = predict_mlp_with_abstention(gate_2b, bge_test, tau_prob=0.70)
    preds_2b_t85, _ = predict_mlp_with_abstention(gate_2b, bge_test, tau_prob=0.85)
    preds_2b_t95, _ = predict_mlp_with_abstention(gate_2b, bge_test, tau_prob=0.95)

    proto_2b = PrototypeCosineRouter().fit(bge_route, y_route)
    preds_2b_proto, sims_2b_proto = proto_2b.predict(bge_test)
    print(f"[2B] 5-fold CV={cv_2b*100:.2f}% | ProtoCos calibrated gamma={proto_2b.gamma}", flush=True)

    # 4. Load existing prediction maps + persistent misroute cache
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

    misroute_cache: dict[str, int] = {}
    if MISROUTE_CACHE_PATH.exists():
        misroute_cache = json.loads(MISROUTE_CACHE_PATH.read_text(encoding="utf-8"))
        for key, val in misroute_cache.items():
            k_str, sname, rid = key.split("|", 2)
            pred_maps[(int(k_str), sname)][rid] = int(val)

    # Collect missing (k_hat, test_id) across primary operating points
    primary_sets = [
        preds_2a_t0,
        preds_2a_t95,
        preds_2a_proto,
        preds_2b_t0,
        preds_2b_t95,
        preds_2b_proto,
    ]
    missing_by_k: dict[int, list[tuple[str, dict[str, Any]]]] = {0: [], 1: [], 2: [], 3: []}
    seen_missing: set[tuple[int, str]] = set()
    for arr in primary_sets:
        for kh, row, sname in zip(arr, test_rows, test_slices):
            k_int = int(kh)
            rid = str(row["id"])
            if rid not in pred_maps[(k_int, sname)] and (k_int, rid) not in seen_missing:
                seen_missing.add((k_int, rid))
                missing_by_k[k_int].append((sname, row))

    total_missing = sum(len(v) for v in missing_by_k.values())
    print(f"[Eval] Filling {total_missing} unique missing (k_hat, test_id) pairs on GPU...", flush=True)
    if total_missing > 0:
        tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID, trust_remote_code=False, local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        base = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_ID,
            dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=False,
            use_kernels=True,
            local_files_only=True,
        )
        base.eval()
        for k in (0, 1, 2, 3):
            items = missing_by_k[k]
            if not items:
                continue
            pm = None
            active = base if k == 0 else PeftModel.from_pretrained(base, str(ADAPTER_PATHS[k]))
            if k != 0:
                pm = active
            active.eval()
            for idx, (sname, row) in enumerate(items, start=1):
                mnt = 512 if sname in {"ifeval_200", "mmlu_pro_140"} else 256
                res = _eval_rows_with_model(active, tok, [row], QWEN_MODEL_ID, max_new_tokens=mnt)
                rid = str(row["id"])
                val = int(res[rid])
                pred_maps[(k, sname)][rid] = val
                misroute_cache[f"{k}|{sname}|{rid}"] = val
                if idx % 10 == 0 or idx == len(items):
                    MISROUTE_CACHE_PATH.write_text(json.dumps(misroute_cache, indent=2), encoding="utf-8")
                    print(f"  [Fill] k={k}: {idx}/{len(items)} done", flush=True)
            if pm is not None:
                base = pm.unload()
                del pm, active
            gc.collect()
            torch.cuda.empty_cache()
        del base
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Build exact summaries + tau sweeps
    def _sweep(preds_map: list[tuple[float, np.ndarray]]) -> list[dict[str, Any]]:
        out = []
        for thr, arr in preds_map:
            s, _ = _summarize_preds(f"thr={thr}", arr, y_test, test_rows, test_slices, pred_maps)
            out.append(
                {
                    "threshold": thr,
                    "route_accuracy_overall": s["route_accuracy_overall"],
                    "k0_abstention_on_ood": s["k0_abstention_on_ood"],
                    "k0_abstention_on_in_domain": s["k0_abstention_on_in_domain"],
                    "ifeval_k0_rate": s["per_slice"]["ifeval_200"]["k0_abstention_rate"],
                    "e2e_accuracy": s["e2e_accuracy"],
                    "e2e_passed": s["e2e_passed"],
                }
            )
        return out

    s_2a_mlp, hits_2a_mlp = _summarize_preds("R_2A_MLP_tau0", preds_2a_t0, y_test, test_rows, test_slices, pred_maps)
    s_2a_mlp_t95, hits_2a_mlp_t95 = _summarize_preds("R_2A_MLP_tau095", preds_2a_t95, y_test, test_rows, test_slices, pred_maps)
    s_2a_proto, hits_2a_proto = _summarize_preds("R_2A_ProtoCos", preds_2a_proto, y_test, test_rows, test_slices, pred_maps)

    s_2b_mlp, hits_2b_mlp = _summarize_preds("R_2B_MLP_tau0", preds_2b_t0, y_test, test_rows, test_slices, pred_maps)
    s_2b_mlp_t95, hits_2b_mlp_t95 = _summarize_preds("R_2B_MLP_tau095", preds_2b_t95, y_test, test_rows, test_slices, pred_maps)
    s_2b_proto, hits_2b_proto = _summarize_preds("R_2B_ProtoCos", preds_2b_proto, y_test, test_rows, test_slices, pred_maps)

    _save_e2e_jsonl("r_2a_mlp", test_rows, hits_2a_mlp, preds_2a_t0)
    _save_e2e_jsonl("r_2a_protocos", test_rows, hits_2a_proto, preds_2a_proto)
    _save_e2e_jsonl("r_2b_mlp", test_rows, hits_2b_mlp, preds_2b_t0)
    _save_e2e_jsonl("r_2b_protocos", test_rows, hits_2b_proto, preds_2b_proto)

    # Exact baseline hit vectors across the same 1,626 rows
    hits_b0 = [int(pred_maps[(0, sn)][str(r["id"])]) for r, sn in zip(test_rows, test_slices)]
    hits_oracle = [int(pred_maps[(int(yt), sn)][str(r["id"])]) for r, yt, sn in zip(test_rows, y_test, test_slices)]

    b1_3dom_maps = {sn: _load_saved_pred_map("b1_univ3_r16_qwen35_4b_bf16", sn) for sn in TEST_SLICES}
    hits_b1_3dom = [int(b1_3dom_maps[sn][str(r["id"])]) for r, sn in zip(test_rows, test_slices)]

    b5_maps = {sn: _load_saved_pred_map("b5_qwen35_9b_4bit", sn) for sn in TEST_SLICES}
    hits_b5 = [int(b5_maps[sn][str(r["id"])]) for r, sn in zip(test_rows, test_slices)]

    mcnemar_table = [
        _mcnemar_pair("R_2A_MLP_tau0", hits_2a_mlp, "B0_4B", hits_b0),
        _mcnemar_pair("R_2A_MLP_tau0", hits_2a_mlp, "B5_9B_4bit", hits_b5),
        _mcnemar_pair("R_2A_MLP_tau0", hits_2a_mlp, "B1_3dom", hits_b1_3dom),
        _mcnemar_pair("R_2A_MLP_tau0", hits_2a_mlp, "Oracle_B4", hits_oracle),
        _mcnemar_pair("R_2A_MLP_tau095", hits_2a_mlp_t95, "B1_3dom", hits_b1_3dom),
        _mcnemar_pair("R_2A_ProtoCos", hits_2a_proto, "B1_3dom", hits_b1_3dom),
        _mcnemar_pair("R_2B_MLP_tau0", hits_2b_mlp, "B0_4B", hits_b0),
        _mcnemar_pair("R_2B_MLP_tau0", hits_2b_mlp, "B5_9B_4bit", hits_b5),
        _mcnemar_pair("R_2B_MLP_tau0", hits_2b_mlp, "B1_3dom", hits_b1_3dom),
        _mcnemar_pair("R_2B_MLP_tau0", hits_2b_mlp, "Oracle_B4", hits_oracle),
        _mcnemar_pair("R_2B_MLP_tau095", hits_2b_mlp_t95, "B1_3dom", hits_b1_3dom),
        _mcnemar_pair("R_2B_ProtoCos", hits_2b_proto, "B1_3dom", hits_b1_3dom),
        _mcnemar_pair("R_2A_MLP_tau0", hits_2a_mlp, "R_2B_MLP_tau0", hits_2b_mlp),
    ]

    report: dict[str, Any] = {
        "seed": seed,
        "d_route_size": len(d_route),
        "test_total": len(test_rows),
        "missing_pairs_filled_on_gpu": total_missing,
        "baselines_1626": {
            "b0_4b_bf16": round(sum(hits_b0) / len(hits_b0), 4),
            "b5_9b_4bit": round(sum(hits_b5) / len(hits_b5), 4),
            "b1_3dom_r16": round(sum(hits_b1_3dom) / len(hits_b1_3dom), 4),
            "oracle_b4": round(sum(hits_oracle) / len(hits_oracle), 4),
        },
        "level_2a_qwen_hidden": {
            "feature_meta": qwen_meta,
            "cv_5fold_h_mean": [round(cv_mean, 4), round(std_mean, 4)],
            "cv_5fold_h_last": [round(cv_last, 4), round(std_last, 4)],
            "selected_pool": best_pool,
            "mlp_gate_params": gate_2a_params,
            "mlp_gate_fp32_mb": round(gate_2a_params * 4 / (1024**2), 3),
            "mlp_gate_cpu_latency": gate_2a_lat,
            "r_2a_mlp_tau0": s_2a_mlp,
            "r_2a_mlp_tau095": s_2a_mlp_t95,
            "r_2a_mlp_tau_sweep": _sweep([(0.0, preds_2a_t0), (0.70, preds_2a_t70), (0.85, preds_2a_t85), (0.95, preds_2a_t95)]),
            "r_2a_protocos": {
                "calibrated_gamma": proto_2a.gamma,
                "summary": s_2a_proto,
                "gamma_sweep": _sweep([(g, proto_2a.predict(qwen_feats["test_h_mean"], gamma=g)[0]) for g in (0.3, 0.5, proto_2a.gamma, 0.7, 0.8)]),
            },
        },
        "level_2b_bge_small": {
            "feature_meta": bge_meta,
            "cv_5fold": [round(cv_2b, 4), round(std_2b, 4)],
            "mlp_gate_params": gate_2b_params,
            "mlp_gate_fp32_mb": round(gate_2b_params * 4 / (1024**2), 3),
            "mlp_gate_cpu_latency": gate_2b_lat,
            "r_2b_mlp_tau0": s_2b_mlp,
            "r_2b_mlp_tau095": s_2b_mlp_t95,
            "r_2b_mlp_tau_sweep": _sweep([(0.0, preds_2b_t0), (0.70, preds_2b_t70), (0.85, preds_2b_t85), (0.95, preds_2b_t95)]),
            "r_2b_protocos": {
                "calibrated_gamma": proto_2b.gamma,
                "summary": s_2b_proto,
                "gamma_sweep": _sweep([(g, proto_2b.predict(bge_test, gamma=g)[0]) for g in (0.5, 0.6, proto_2b.gamma, 0.75, 0.85)]),
            },
        },
        "mcnemar_comparisons": mcnemar_table,
    }
    save_run_log(out_path, report)
    print(f"[NeuralRouters] Saved summary to {out_path}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1B Level 2A & 2B neural routers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results/stage1b_neural_routers_summary.json"))
    args = parser.parse_args()
    run_neural_routers(seed=args.seed, out_path=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
