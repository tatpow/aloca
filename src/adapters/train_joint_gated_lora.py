"""Level 3: Unsupervised per-query Joint Gated LoRA trainer (hard top-1 straight-through + aux-loss-free bias)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str((Path.cwd() / "models" / "hf_cache").resolve())
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from src.adapters.merge_adapters import dir_size_mb, flatten_saved_adapter
from src.adapters.train_lora import (
    QWEN35_TEXT_LINEAR_TARGETS,
    CompletionDataset,
    _collate_fn,
    prepare_training_items,
)
from src.profiling.resources import ResourceTracker, save_run_log


class JointPromptGate(nn.Module):
    """Bounded Residual Cosine Gate mapping L2-normalized prompt states to K expert logits."""

    def __init__(
        self,
        in_dim: int = 2560,
        hidden_dim: int = 256,
        num_experts: int = 3,
        dropout: float = 0.1,
        logit_scale: float = 4.0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.logit_scale = float(logit_scale)
        self.res_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, in_dim),
        )
        # Zero-init final projection so at step 0 h_proj == F.normalize(h)
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_experts, in_dim), p=2, dim=-1))

    @torch.no_grad()
    def init_prototypes(self, centroids: torch.Tensor) -> None:
        self.prototypes.copy_(F.normalize(centroids.to(self.prototypes.device, dtype=self.prototypes.dtype), p=2, dim=-1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h_proj = F.normalize(h + self.res_mlp(h), p=2, dim=-1)
        p_norm = F.normalize(self.prototypes, p=2, dim=-1)
        return self.logit_scale * (h_proj @ p_norm.T)


def update_router_bias(
    router_bias: torch.Tensor,
    step_counts: list[int],
    bias_lr: float = 0.02,
    clip_val: float = 2.0,
) -> torch.Tensor:
    """DeepSeek-V3 style auxiliary-loss-free load balancing bias update."""
    total = max(1, sum(step_counts))
    k = len(step_counts)
    target_frac = 1.0 / k
    with torch.no_grad():
        for i, cnt in enumerate(step_counts):
            frac = cnt / total
            delta = target_frac - frac
            if delta > 0:
                router_bias[i] += bias_lr
            elif delta < 0:
                router_bias[i] -= bias_lr
        router_bias.clamp_(-clip_val, clip_val)
    return router_bias


def _pool_prompt_hidden(
    hs_base: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    max_prompt_tokens: int = 512,
) -> torch.Tensor:
    """Mean-pool frozen base hidden states over first ``max_prompt_tokens`` prompt tokens."""
    prompt_mask = (labels == -100) & (attention_mask == 1)
    if not prompt_mask.any():
        prompt_mask = attention_mask == 1
    if prompt_mask.shape[1] > max_prompt_tokens:
        prompt_mask = prompt_mask.clone()
        prompt_mask[:, max_prompt_tokens:] = False
        if not prompt_mask.any():
            prompt_mask = (attention_mask == 1).clone()
            prompt_mask[:, max_prompt_tokens:] = False
    m = prompt_mask.unsqueeze(-1).float()
    pooled = (hs_base.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
    return F.normalize(pooled, p=2, dim=-1)


def joint_gated_step_loss(
    peft_model: Any,
    gate: JointPromptGate,
    router_bias: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    gumbel_scale: float = 0.2,
    temperature: float = 1.0,
) -> tuple[torch.Tensor | None, int | None, torch.Tensor | None]:
    """Compute completion-only CE loss with hard top-1 expert forward and straight-through gate gradient.

    Returns ``(loss_ce, selected_expert_idx, gate_probs)``.
    """
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    if not valid_mask.any():
        return None, None, None
    valid_targets = shift_labels[valid_mask]

    base = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model

    # 1. Frozen base forward (no grad) to compute prompt representation h_prompt and base completion hidden
    with torch.no_grad():
        with peft_model.disable_adapter():
            base_out = base.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        hs_base = base_out.last_hidden_state
        h_prompt = _pool_prompt_hidden(hs_base, input_ids, attention_mask, labels).detach()
        valid_hidden_base = hs_base[:, :-1, :][valid_mask].detach()

    # 2. Gate forward & hard top-1 selection with Gumbel exploration + aux-loss-free bias
    logits_g = gate(h_prompt.to(next(gate.parameters()).dtype))  # [1, K]
    probs_g = F.softmax(logits_g / temperature, dim=-1)
    with torch.no_grad():
        if gumbel_scale > 0.0:
            u = torch.rand_like(logits_g).clamp_(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            score = logits_g.detach() + router_bias.to(logits_g.device) + gumbel_scale * gumbel
        else:
            score = logits_g.detach() + router_bias.to(logits_g.device)
        k_hat = int(torch.argmax(score[0]).item())

    # 3. Active expert forward (gradients enabled ONLY on selected expert exp_{k_hat})
    peft_model.set_adapter(f"exp_{k_hat}")
    exp_out = base.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    valid_hidden_exp = exp_out.last_hidden_state[:, :-1, :][valid_mask]

    # 4. Unit-scale straight-through combination: forward equals valid_hidden_exp exactly,
    # backward sends gradient both to exp_{k_hat} and through p[0, k_hat] to gate.
    p_sel = probs_g[0, k_hat]
    w_st = 1.0 + (p_sel - p_sel.detach())
    valid_hidden_out = valid_hidden_base + w_st.to(valid_hidden_exp.dtype) * (valid_hidden_exp - valid_hidden_base)

    logits_tok = base.lm_head(valid_hidden_out)
    loss_ce = F.cross_entropy(logits_tok.float(), valid_targets)
    return loss_ce, k_hat, probs_g.detach()


def train_joint_gated_lora(
    output_dir: Path,
    run_name: str,
    model_id: str = "Qwen/Qwen3.5-4B",
    num_experts: int = 3,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    hidden_dim: int = 256,
    lr_lora: float = 2e-4,
    lr_gate: float = 3e-4,
    epochs: int = 1,
    grad_accum: int = 16,
    max_seq_len: int = 2048,
    max_samples: int = 1600,
    max_steps: int | None = None,
    seed: int = 42,
    bias_lr: float = 0.1,
    balance_coef: float = 0.05,
) -> dict[str, Any]:
    """Train K LoRA experts jointly with an unsupervised per-query JointPromptGate."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenized, skipped_fmt, skipped_len = prepare_training_items(
        domain="universal_3dom",
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        max_samples=max_samples,
        seed=seed,
    )
    if not tokenized:
        raise RuntimeError("No training samples prepared for universal_3dom.")

    print(
        f"[JointGated] run={run_name} | K={num_experts} | r={lora_r} | "
        f"kept={len(tokenized)} | skipped_fmt={skipped_fmt} | skipped_len={skipped_len}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
        use_kernels=False,
        local_files_only=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=QWEN35_TEXT_LINEAR_TARGETS,
    )
    peft_model = get_peft_model(model, lora_cfg, adapter_name="exp_0")
    for k in range(1, num_experts):
        peft_model.add_adapter(f"exp_{k}", lora_cfg)
    peft_model.set_adapter("exp_0")

    # Ensure ALL K experts remain trainable simultaneously
    lora_params: list[nn.Parameter] = []
    for name, p in peft_model.named_parameters():
        if "lora_" in name:
            p.requires_grad = True
            lora_params.append(p)
        else:
            p.requires_grad = False

    in_dim = int(model.config.text_config.hidden_size) if hasattr(model.config, "text_config") else int(model.config.hidden_size)
    gate = JointPromptGate(in_dim=in_dim, hidden_dim=hidden_dim, num_experts=num_experts, dropout=0.1).to(
        device="cuda:0", dtype=torch.float32
    )
    gate_params = list(gate.parameters())
    router_bias = torch.zeros(num_experts, dtype=torch.float32, device="cuda:0")

    # Unsupervised K-means prototype initialization on unlabeled prompt hidden states
    init_n = min(300, len(tokenized))
    print(f"[JointGated] Extracting {init_n} unlabeled prompt vectors for K-means prototype init...", flush=True)
    init_vecs: list[torch.Tensor] = []
    base_ref = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
    peft_model.eval()
    with torch.no_grad(), peft_model.disable_adapter():
        for i in range(init_n):
            b = _collate_fn([tokenized[i]], int(tokenizer.pad_token_id))
            b = {k: v.to("cuda:0", non_blocking=True) for k, v in b.items()}
            out = base_ref.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False)
            hp = _pool_prompt_hidden(out.last_hidden_state, b["input_ids"], b["attention_mask"], b["labels"])
            init_vecs.append(hp.cpu())
    h_init_mat = torch.cat(init_vecs, dim=0).numpy()
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=num_experts, random_state=seed, n_init=10).fit(h_init_mat)
    gate.init_prototypes(torch.tensor(km.cluster_centers_, dtype=torch.float32))
    print(f"[JointGated] Unsupervised K-means init cluster sizes: {[int((km.labels_ == k).sum()) for k in range(num_experts)]}", flush=True)
    torch.cuda.empty_cache()

    total_lora = sum(p.numel() for p in lora_params)
    total_gate = sum(p.numel() for p in gate_params)
    print(f"[JointGated] lora_params={total_lora:,} (x{num_experts}) | gate_params={total_gate:,} | in_dim={in_dim}", flush=True)

    ds = CompletionDataset(tokenized)
    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=True,
        collate_fn=lambda b: _collate_fn(b, int(tokenizer.pad_token_id)),
    )

    import bitsandbytes as bnb

    optimizer = bnb.optim.PagedAdamW8bit(
        [
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
            {"params": gate_params, "lr": lr_gate, "weight_decay": 0.01},
        ]
    )
    steps_per_epoch = math.ceil(len(loader) / grad_accum)
    planned_steps = max_steps if max_steps is not None else steps_per_epoch * epochs
    warmup_steps = max(1, int(0.05 * planned_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, planned_steps)

    loss_history: list[dict[str, Any]] = []
    global_counts = [0] * num_experts
    step_counts = [0] * num_experts
    ema_load = torch.full((num_experts,), 1.0 / num_experts, dtype=torch.float32, device="cuda:0")
    global_step = 0
    accum_loss = 0.0
    micro_count = 0
    last_gate_grad_norm = 0.0

    peft_model.train()
    gate.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.perf_counter()

    with ResourceTracker(device=0) as tr:
        for _epoch in range(epochs):
            for batch in loader:
                batch = {k: v.to("cuda:0", non_blocking=True) for k, v in batch.items()}
                progress = global_step / max(1, planned_steps)
                gumbel_scale = max(0.05, 0.25 - 0.20 * progress)

                loss_ce, k_hat, probs_g = joint_gated_step_loss(
                    peft_model=peft_model,
                    gate=gate,
                    router_bias=router_bias,
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    gumbel_scale=gumbel_scale,
                    temperature=1.0,
                )
                if loss_ce is None or k_hat is None or probs_g is None:
                    continue
                if not torch.isfinite(loss_ce):
                    raise RuntimeError(f"Non-finite loss at step {global_step}: {loss_ce.item()}")

                # Differentiable Switch-style balance loss using detached EMA load
                one_hot = torch.zeros(num_experts, dtype=torch.float32, device="cuda:0")
                one_hot[k_hat] = 1.0
                ema_load = 0.95 * ema_load + 0.05 * one_hot
                loss_bal = balance_coef * num_experts * torch.sum(ema_load * probs_g[0])
                loss_total = loss_ce + loss_bal

                (loss_total / grad_accum).backward()
                accum_loss += float(loss_ce.detach().item())
                micro_count += 1
                step_counts[k_hat] += 1
                global_counts[k_hat] += 1

                if micro_count == grad_accum:
                    last_gate_grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(gate_params, max_norm=1.0).item()
                    )
                    torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    # Auxiliary-loss-free load balancing bias update
                    update_router_bias(router_bias, step_counts, bias_lr=bias_lr, clip_val=4.0)

                    mean_loss = accum_loss / micro_count
                    accum_loss = 0.0
                    micro_count = 0

                    if global_step == 1 or global_step == 5 or global_step % 10 == 0 or global_step == planned_steps:
                        elapsed = time.perf_counter() - t0
                        sec_per_step = elapsed / max(global_step, 1)
                        eta_min = (planned_steps - global_step) * sec_per_step / 60.0
                        bias_list = [round(float(x), 3) for x in router_bias.detach().cpu().tolist()]
                        loss_history.append(
                            {
                                "step": global_step,
                                "loss": round(mean_loss, 4),
                                "gate_grad_norm": round(last_gate_grad_norm, 5),
                                "step_counts": list(step_counts),
                                "global_counts": list(global_counts),
                                "router_bias": bias_list,
                                "elapsed_s": round(elapsed, 1),
                            }
                        )
                        print(
                            f"  [step {global_step}/{planned_steps}] loss={mean_loss:.4f} | "
                            f"g_grad={last_gate_grad_norm:.4f} | counts={step_counts} | "
                            f"global={global_counts} | bias={bias_list} | {sec_per_step:.1f}s/st | ETA={eta_min:.1f}m",
                            flush=True,
                        )
                    if global_step % 10 == 0:
                        torch.cuda.empty_cache()
                    step_counts = [0] * num_experts

                    if max_steps is not None and global_step >= max_steps:
                        break
            if max_steps is not None and global_step >= max_steps:
                break

    elapsed_s = time.perf_counter() - t0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    expert_sizes_mb: dict[str, float] = {}
    for k in range(num_experts):
        name = f"exp_{k}"
        tmp_dir = output_dir / f".tmp_{name}"
        peft_model.save_pretrained(str(tmp_dir), selected_adapters=[name])
        final_exp_dir = output_dir / name
        flatten_saved_adapter(tmp_dir, name, final_exp_dir)
        expert_sizes_mb[name] = dir_size_mb(final_exp_dir)

    gate_ckpt = {
        "in_dim": in_dim,
        "hidden_dim": hidden_dim,
        "num_experts": num_experts,
        "seed": seed,
        "state_dict": {k: v.detach().cpu() for k, v in gate.state_dict().items()},
        "router_bias": router_bias.detach().cpu(),
    }
    torch.save(gate_ckpt, output_dir / "gate.pt")
    gate_mb = round((output_dir / "gate.pt").stat().st_size / (1024**2), 3)

    report: dict[str, Any] = {
        "run_name": run_name,
        "model_id": model_id,
        "num_experts": num_experts,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lr_lora": lr_lora,
        "lr_gate": lr_gate,
        "grad_accum": grad_accum,
        "max_seq_len": max_seq_len,
        "max_samples_per_domain": max_samples,
        "samples_kept": len(tokenized),
        "samples_skipped_format": skipped_fmt,
        "samples_skipped_len": skipped_len,
        "seed": seed,
        "steps_completed": global_step,
        "elapsed_s": round(elapsed_s, 2),
        "global_expert_counts": global_counts,
        "final_router_bias": [round(float(x), 4) for x in router_bias.detach().cpu().tolist()],
        "expert_sizes_mb": expert_sizes_mb,
        "gate_size_mb": gate_mb,
        "lora_params_total": total_lora,
        "gate_params": total_gate,
        "output_dir": str(output_dir),
        "vram": {
            "peak_torch_allocated_mb": tr.metrics["peak_torch_allocated_mb"],
            "peak_torch_reserved_mb": tr.metrics["peak_torch_reserved_mb"],
            "process_nvml_end_mb": tr.metrics["process_nvml_end_mb"],
        },
        "loss_history": loss_history,
    }
    log_path = Path("results") / f"train_{run_name}.json"
    save_run_log(log_path, report)
    print(
        f"[JointGated] Done {run_name} in {elapsed_s/60:.1f}m | counts={global_counts} | "
        f"peak_alloc={tr.metrics['peak_torch_allocated_mb']} MiB | log={log_path}",
        flush=True,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Level 3 Joint Gated LoRA.")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/aloca_4b_joint_moe_s42"))
    parser.add_argument("--run-name", type=str, default="aloca_4b_joint_moe_s42")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--num-experts", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=1600)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_joint_gated_lora(
        output_dir=args.output_dir,
        run_name=args.run_name,
        model_id=args.model,
        num_experts=args.num_experts,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        grad_accum=args.grad_accum,
        max_samples=args.max_samples,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
