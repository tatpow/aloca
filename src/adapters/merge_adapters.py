"""Direct safetensors static adapter merging (B3a: TIES-SVD, B3b: lossless Task Arithmetic via cat)."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from peft.utils.merge_utils import ties
from safetensors.torch import load_file, save_file

from src.profiling.resources import save_run_log


def dir_size_mb(path: Path) -> float:
    """Compute recursive directory size in MiB."""
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024**2), 2)


def flatten_saved_adapter(parent_dir: Path, adapter_name: str, target_dir: Path) -> None:
    """Move PEFT's saved subdirectory ``parent_dir/<adapter_name>`` to ``target_dir`` root."""
    src_dir = parent_dir / adapter_name
    if not (src_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"Expected adapter_config.json in {src_dir}")
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        shutil.move(str(item), str(target_dir / item.name))
    shutil.rmtree(parent_dir, ignore_errors=True)


def merge_ties_svd_layer(
    a1: torch.Tensor,
    b1: torch.Tensor,
    scale1: float,
    a2: torch.Tensor,
    b2: torch.Tensor,
    scale2: float,
    weights: list[float],
    density: float = 0.5,
    svd_rank: int = 16,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge one LoRA layer pair via official PEFT TIES in delta-W space + rank-r SVD."""
    d1 = (b1.float() @ a1.float()) * scale1
    d2 = (b2.float() @ a2.float()) * scale2
    w_tensor = torch.tensor(weights, dtype=torch.float32, device=d1.device)
    dw = ties([d1, d2], w_tensor, density=density, majority_sign_method="total")

    min_dim = min(dw.shape)
    if min_dim <= svd_rank * 2:
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        b_new = (u[:, :svd_rank] * s[:svd_rank]).contiguous()
        a_new = vh[:svd_rank, :].contiguous()
    else:
        torch.manual_seed(seed)
        if dw.is_cuda:
            torch.cuda.manual_seed_all(seed)
        q = min(svd_rank + 16, min_dim)
        u, s, v = torch.svd_lowrank(dw, q=q, niter=4)
        b_new = (u[:, :svd_rank] * s[:svd_rank]).contiguous()
        a_new = v[:, :svd_rank].T.contiguous()

    return a_new, b_new


def merge_ta_cat_layer(
    a1: torch.Tensor,
    b1: torch.Tensor,
    scale1: float,
    a2: torch.Tensor,
    b2: torch.Tensor,
    scale2: float,
    weights: list[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lossless Task Arithmetic merge via rank concatenation: B_cat @ A_cat == sum w_i * s_i * B_i @ A_i."""
    w1, w2 = float(weights[0]), float(weights[1])
    b_cat = torch.cat([w1 * scale1 * b1.float(), w2 * scale2 * b2.float()], dim=1).contiguous()
    a_cat = torch.cat([a1.float(), a2.float()], dim=0).contiguous()
    return a_cat, b_cat


def _save_adapter_dir(
    out_dir: Path,
    state_dict: dict[str, torch.Tensor],
    base_cfg: dict[str, Any],
    rank: int,
    alpha: int,
) -> float:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(base_cfg)
    cfg["r"] = int(rank)
    cfg["lora_alpha"] = int(alpha)
    (out_dir / "adapter_config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_file(state_dict, str(out_dir / "adapter_model.safetensors"))
    return dir_size_mb(out_dir)


def run_b3_merges(
    sql_adapter: Path = Path("checkpoints/aloca_4b_sql_s42"),
    tools_adapter: Path = Path("checkpoints/aloca_4b_tools_s42"),
    ties_out: Path = Path("checkpoints/b3_ties_svd_s42"),
    cat_out: Path = Path("checkpoints/b3_ta_cat_s42"),
    density: float = 0.5,
    svd_rank: int = 16,
    weights: list[float] | None = None,
    device: str | None = None,
    seed: int = 42,
    log_path: Path = Path("results/merge_b3_s42.json"),
) -> dict[str, Any]:
    """Create B3a (TIES-SVD, r=16) and B3b (lossless Task Arithmetic concat, r=32) from safetensors."""
    merge_weights = weights if weights is not None else [0.5, 0.5]
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    if not sql_adapter.exists() or not tools_adapter.exists():
        raise FileNotFoundError(f"Missing specialist adapters: {sql_adapter}, {tools_adapter}")

    cfg1 = json.loads((sql_adapter / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((tools_adapter / "adapter_config.json").read_text(encoding="utf-8"))
    scale1 = float(cfg1["lora_alpha"]) / float(cfg1["r"])
    scale2 = float(cfg2["lora_alpha"]) / float(cfg2["r"])

    sd1 = load_file(str(sql_adapter / "adapter_model.safetensors"), device="cpu")
    sd2 = load_file(str(tools_adapter / "adapter_model.safetensors"), device="cpu")
    if set(sd1.keys()) != set(sd2.keys()):
        raise ValueError("Adapter safetensors keys do not match between sql and tools adapters.")

    a_keys = sorted(k for k in sd1 if k.endswith(".lora_A.weight"))
    num_layers = len(a_keys)
    print(
        f"[Merge] Merging {num_layers} layers ({len(sd1)} keys) on {dev} | "
        f"scale1={scale1}, scale2={scale2}, weights={merge_weights}",
        flush=True,
    )

    t0 = time.perf_counter()
    ties_sd: dict[str, torch.Tensor] = {}
    cat_sd: dict[str, torch.Tensor] = {}
    t_ties_total = 0.0
    t_cat_total = 0.0

    for idx, ka in enumerate(a_keys, start=1):
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        a1 = sd1[ka].to(dev)
        b1 = sd1[kb].to(dev)
        a2 = sd2[ka].to(dev)
        b2 = sd2[kb].to(dev)

        t1 = time.perf_counter()
        a_ties, b_ties = merge_ties_svd_layer(
            a1, b1, scale1, a2, b2, scale2, merge_weights, density=density, svd_rank=svd_rank, seed=seed
        )
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        t_ties_total += time.perf_counter() - t1
        ties_sd[ka] = a_ties.to(device="cpu", dtype=torch.float32)
        ties_sd[kb] = b_ties.to(device="cpu", dtype=torch.float32)

        t2 = time.perf_counter()
        a_cat, b_cat = merge_ta_cat_layer(a1, b1, scale1, a2, b2, scale2, merge_weights)
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        t_cat_total += time.perf_counter() - t2
        cat_sd[ka] = a_cat.to(device="cpu", dtype=torch.float32)
        cat_sd[kb] = b_cat.to(device="cpu", dtype=torch.float32)

        if idx % 40 == 0 or idx == num_layers:
            print(
                f"  [Merge] {idx}/{num_layers} layers | ties_svd={t_ties_total:.1f}s | cat={t_cat_total:.2f}s",
                flush=True,
            )

    ties_mb = _save_adapter_dir(ties_out, ties_sd, cfg1, rank=svd_rank, alpha=svd_rank)
    cat_rank = int(cfg1["r"]) + int(cfg2["r"])
    cat_mb = _save_adapter_dir(cat_out, cat_sd, cfg1, rank=cat_rank, alpha=cat_rank)

    results: dict[str, Any] = {
        "sql_adapter": str(sql_adapter),
        "tools_adapter": str(tools_adapter),
        "sql_size_mb": dir_size_mb(sql_adapter),
        "tools_size_mb": dir_size_mb(tools_adapter),
        "num_layers": num_layers,
        "num_keys": len(sd1),
        "weights": merge_weights,
        "device": dev,
        "seed": seed,
        "merges": {
            "b3a_ties_svd": {
                "combination_type": "ties_svd",
                "density": density,
                "svd_rank": svd_rank,
                "lora_alpha": svd_rank,
                "scaling": 1.0,
                "output_dir": str(ties_out),
                "size_mb": ties_mb,
                "elapsed_s": round(t_ties_total, 2),
            },
            "b3b_ta_cat": {
                "combination_type": "cat",
                "rank": cat_rank,
                "lora_alpha": cat_rank,
                "scaling": 1.0,
                "output_dir": str(cat_out),
                "size_mb": cat_mb,
                "elapsed_s": round(t_cat_total, 2),
            },
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    save_run_log(log_path, results)
    print(f"[Merge] Saved B3a -> {ties_out} ({ties_mb} MiB) | B3b -> {cat_out} ({cat_mb} MiB)", flush=True)
    print(f"[Merge] Logged metadata to {log_path}", flush=True)
    return results


def merge_ties_svd_multi_layer(
    adapters_ab: list[tuple[torch.Tensor, torch.Tensor, float]],
    weights: list[float],
    density: float = 0.5,
    svd_rank: int = 16,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge N LoRA layer pairs via official PEFT TIES in delta-W space + rank-r SVD."""
    deltas = [(b.float() @ a.float()) * float(s) for a, b, s in adapters_ab]
    w_tensor = torch.tensor(weights, dtype=torch.float32, device=deltas[0].device)
    dw = ties(deltas, w_tensor, density=density, majority_sign_method="total")

    min_dim = min(dw.shape)
    if min_dim <= svd_rank * 2:
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        b_new = (u[:, :svd_rank] * s[:svd_rank]).contiguous()
        a_new = vh[:svd_rank, :].contiguous()
    else:
        torch.manual_seed(seed)
        if dw.is_cuda:
            torch.cuda.manual_seed_all(seed)
        q = min(svd_rank + 16, min_dim)
        u, s, v = torch.svd_lowrank(dw, q=q, niter=4)
        b_new = (u[:, :svd_rank] * s[:svd_rank]).contiguous()
        a_new = v[:, :svd_rank].T.contiguous()

    return a_new, b_new


def run_multi_ties_svd_merge(
    adapter_dirs: list[Path],
    out_dir: Path,
    density: float = 0.5,
    svd_rank: int = 16,
    weights: list[float] | None = None,
    device: str | None = None,
    seed: int = 42,
    log_path: Path = Path("results/merge_b3_3dom_s42.json"),
) -> dict[str, Any]:
    """Merge N LoRA adapters via TIES-SVD directly from safetensors."""
    if len(adapter_dirs) < 2:
        raise ValueError("Provide at least 2 adapters to merge.")
    merge_weights = weights if weights is not None else [1.0 / len(adapter_dirs)] * len(adapter_dirs)
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    cfgs = [json.loads((d / "adapter_config.json").read_text(encoding="utf-8")) for d in adapter_dirs]
    scales = [float(c["lora_alpha"]) / float(c["r"]) for c in cfgs]
    sds = [load_file(str(d / "adapter_model.safetensors"), device="cpu") for d in adapter_dirs]
    base_keys = set(sds[0].keys())
    for sd in sds[1:]:
        if set(sd.keys()) != base_keys:
            raise ValueError("Adapter safetensors keys do not match across provided adapters.")

    a_keys = sorted(k for k in sds[0] if k.endswith(".lora_A.weight"))
    num_layers = len(a_keys)
    print(
        f"[Merge-N] Merging {len(adapter_dirs)} adapters ({num_layers} layers) on {dev} | weights={[round(w,4) for w in merge_weights]}",
        flush=True,
    )
    t0 = time.perf_counter()
    out_sd: dict[str, torch.Tensor] = {}
    for idx, ka in enumerate(a_keys, start=1):
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        ab_list = [(sd[ka].to(dev), sd[kb].to(dev), sc) for sd, sc in zip(sds, scales)]
        a_new, b_new = merge_ties_svd_multi_layer(
            ab_list, merge_weights, density=density, svd_rank=svd_rank, seed=seed
        )
        out_sd[ka] = a_new.to(device="cpu", dtype=torch.float32)
        out_sd[kb] = b_new.to(device="cpu", dtype=torch.float32)
        if idx % 40 == 0 or idx == num_layers:
            print(f"  [Merge-N] {idx}/{num_layers} layers | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    size_mb = _save_adapter_dir(out_dir, out_sd, cfgs[0], rank=svd_rank, alpha=svd_rank)
    elapsed_s = round(time.perf_counter() - t0, 2)
    results: dict[str, Any] = {
        "adapters": [str(d) for d in adapter_dirs],
        "adapter_sizes_mb": [dir_size_mb(d) for d in adapter_dirs],
        "num_layers": num_layers,
        "weights": merge_weights,
        "density": density,
        "svd_rank": svd_rank,
        "device": dev,
        "seed": seed,
        "output_dir": str(out_dir),
        "size_mb": size_mb,
        "elapsed_s": elapsed_s,
    }
    save_run_log(log_path, results)
    print(f"[Merge-N] Saved -> {out_dir} ({size_mb} MiB) in {elapsed_s}s | log={log_path}", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Create B3 static merges directly from safetensors.")
    parser.add_argument("--adapters", nargs="+", type=Path, default=None, help="N adapters for multi-domain TIES-SVD merge")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/b3_3dom_ties_svd_s42"))
    parser.add_argument("--sql-adapter", type=Path, default=Path("checkpoints/aloca_4b_sql_s42"))
    parser.add_argument("--tools-adapter", type=Path, default=Path("checkpoints/aloca_4b_tools_s42"))
    parser.add_argument("--ties-out", type=Path, default=Path("checkpoints/b3_ties_svd_s42"))
    parser.add_argument("--cat-out", type=Path, default=Path("checkpoints/b3_ta_cat_s42"))
    parser.add_argument("--density", type=float, default=0.5)
    parser.add_argument("--svd-rank", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-path", type=Path, default=Path("results/merge_b3_s42.json"))
    args = parser.parse_args()

    if args.adapters:
        run_multi_ties_svd_merge(
            adapter_dirs=args.adapters,
            out_dir=args.out_dir,
            density=args.density,
            svd_rank=args.svd_rank,
            device=args.device,
            seed=args.seed,
            log_path=args.log_path,
        )
        return 0

    run_b3_merges(
        sql_adapter=args.sql_adapter,
        tools_adapter=args.tools_adapter,
        ties_out=args.ties_out,
        cat_out=args.cat_out,
        density=args.density,
        svd_rank=args.svd_rank,
        device=args.device,
        seed=args.seed,
        log_path=args.log_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
