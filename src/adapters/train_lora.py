"""Assistant-only LoRA / QLoRA trainer for Aloca specialists on Qwen/Qwen3.5."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str((Path.cwd() / "models" / "hf_cache").resolve())
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from src.data.schemas import read_jsonl
from src.eval.bfcl_grader import parse_tool_calls
from src.profiling.resources import ResourceTracker, save_run_log

# Verified Qwen3.5 text-backbone linear leaf names (Vision Encoder excluded by AutoModelForCausalLM;
# lm_head intentionally excluded from LoRA targets).
QWEN35_TEXT_LINEAR_TARGETS: list[str] = [
    "in_proj_a",
    "in_proj_b",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

DOMAIN_TRAIN_PATHS: dict[str, Path] = {
    "bird_sql": Path("data/processed/bird_sql/train.jsonl"),
    "bfcl_tools": Path("data/processed/bfcl_tools/train.jsonl"),
    "biomed_mcqa": Path("data/processed/biomed_mcqa/train.jsonl"),
}


def format_target_text(
    domain: str,
    reference: str,
    metadata: dict[str, Any] | None = None,
) -> str | None:
    """Normalize training target text to match Aloca inference prompts and graders.

    Returns None when a sample should be skipped (e.g., malformed bracket tool call).
    """
    ref = str(reference or "").strip()
    if not ref:
        return None

    if domain == "bird_sql":
        if ref.startswith("```"):
            return ref
        return f"```sql\n{ref}\n```"

    if domain == "bfcl_tools":
        calls = parse_tool_calls(ref)
        if calls:
            blocks: list[str] = []
            for call in calls:
                fname, args = next(iter(call.items()))
                payload = json.dumps({"name": fname, "arguments": args}, ensure_ascii=False)
                blocks.append(f"<tool_call>{payload}</tool_call>")
            return "\n".join(blocks)
        # Keep genuine natural-language refusals/abstentions; drop unparseable bracket calls
        if ref.startswith("["):
            return None
        return ref

    if domain == "biomed_mcqa":
        exp = str((metadata or {}).get("explanation") or "").strip()
        if exp:
            return f"{exp}\n\nAnswer: {ref}"
        return f"Answer: {ref}"

    raise ValueError(f"Unsupported training domain: {domain}")


def tokenize_completion_only(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    target_text: str,
    max_seq_len: int = 2048,
    min_target_tokens: int = 4,
) -> dict[str, list[int]] | None:
    """Tokenize chat prompt + target with assistant-only loss masking (-100 on prompt tokens)."""
    messages: list[dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_prompt})
    try:
        prompt_str = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt_str = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    target_ids = tokenizer.encode(target_text, add_special_tokens=False)
    if tokenizer.eos_token_id is not None:
        target_ids = target_ids + [int(tokenizer.eos_token_id)]

    if len(target_ids) < min_target_tokens:
        return None
    if len(prompt_ids) + len(target_ids) > max_seq_len:
        # Leave at least 32 tokens for the answer if prompt is very long
        if len(prompt_ids) > max_seq_len - 32:
            return None
        target_ids = target_ids[: max_seq_len - len(prompt_ids)]
        if len(target_ids) < min_target_tokens:
            return None

    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


class CompletionDataset(Dataset):
    """In-memory tokenized dataset with completion-only labels."""

    def __init__(self, items: list[dict[str, list[int]]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.items[idx]


def _collate_fn(batch: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for x in batch:
        pad_n = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
        attn_mask.append(x["attention_mask"] + [0] * pad_n)
        labels.append(x["labels"] + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024**2), 2)


def compute_completion_only_loss(
    peft_model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor | None:
    """Compute exact cross-entropy ONLY on completion tokens (labels != -100).

    Avoids materializing full [B, seq_len, 248320] FP32 logits across prompt tokens,
    cutting peak VRAM by ~4-5 GiB while producing mathematically identical gradients.
    """
    base = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
    trunk_out = base.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    hidden = trunk_out.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    if not valid_mask.any():
        return None
    valid_hidden = hidden[valid_mask]
    valid_targets = shift_labels[valid_mask]
    logits = base.lm_head(valid_hidden)
    return F.cross_entropy(logits.float(), valid_targets)


def _prepare_single_domain_items(
    domain: str,
    tokenizer: Any,
    max_seq_len: int,
    max_samples: int | None,
    seed: int,
) -> tuple[list[dict[str, list[int]]], int, int]:
    """Load, shuffle, format, and tokenize valid completion-only rows for one domain."""
    data_path = DOMAIN_TRAIN_PATHS[domain]
    raw_rows = read_jsonl(data_path)
    rng = random.Random(seed)
    rng.shuffle(raw_rows)

    tokenized: list[dict[str, list[int]]] = []
    skipped_format = 0
    skipped_len = 0
    for row in raw_rows:
        if max_samples is not None and len(tokenized) >= max_samples:
            break
        target = format_target_text(domain, str(row.get("reference", "")), row.get("metadata"))
        if target is None:
            skipped_format += 1
            continue
        item = tokenize_completion_only(
            tokenizer=tokenizer,
            system_prompt=str(row.get("system_prompt", "")),
            user_prompt=str(row["prompt"]),
            target_text=target,
            max_seq_len=max_seq_len,
        )
        if item is None:
            skipped_len += 1
            continue
        tokenized.append(item)
    return tokenized, skipped_format, skipped_len


def prepare_training_items(
    domain: str,
    tokenizer: Any,
    max_seq_len: int = 2048,
    max_samples: int | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, list[int]]], int, int]:
    """Prepare tokenized training items for a single domain or balanced universal mix."""
    if domain in DOMAIN_TRAIN_PATHS:
        return _prepare_single_domain_items(domain, tokenizer, max_seq_len, max_samples, seed)

    if domain == "universal":
        all_items: list[dict[str, list[int]]] = []
        total_skipped_fmt = 0
        total_skipped_len = 0
        for sub_domain in ("bfcl_tools", "bird_sql"):
            items, s_fmt, s_len = _prepare_single_domain_items(
                sub_domain, tokenizer, max_seq_len, max_samples, seed
            )
            all_items.extend(items)
            total_skipped_fmt += s_fmt
            total_skipped_len += s_len
        random.Random(seed).shuffle(all_items)
        return all_items, total_skipped_fmt, total_skipped_len

    if domain == "universal_3dom":
        all_items = []
        total_skipped_fmt = 0
        total_skipped_len = 0
        for sub_domain in ("bfcl_tools", "biomed_mcqa", "bird_sql"):
            items, s_fmt, s_len = _prepare_single_domain_items(
                sub_domain, tokenizer, max_seq_len, max_samples, seed
            )
            all_items.extend(items)
            total_skipped_fmt += s_fmt
            total_skipped_len += s_len
        random.Random(seed).shuffle(all_items)
        return all_items, total_skipped_fmt, total_skipped_len

    raise ValueError(f"Unsupported training domain: {domain}")


def train_lora(
    domain: str,
    output_dir: Path,
    run_name: str,
    model_id: str = "Qwen/Qwen3.5-4B",
    precision: str = "bf16",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lr: float = 2e-4,
    epochs: int = 1,
    grad_accum: int = 16,
    max_seq_len: int = 2048,
    max_samples: int | None = None,
    max_steps: int | None = None,
    seed: int = 42,
    use_kernels: bool = True,
) -> dict[str, Any]:
    """Train a single PEFT LoRA adapter on one Aloca domain (or universal mix) and save adapter + JSON log."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenized, skipped_format, skipped_len = prepare_training_items(
        domain=domain,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        max_samples=max_samples,
        seed=seed,
    )

    if not tokenized:
        raise RuntimeError(f"No valid training samples prepared for domain={domain}")

    print(
        f"[Train] run={run_name} | domain={domain} | precision={precision} | r={lora_r} | "
        f"kept={len(tokenized)} | skipped_fmt={skipped_format} | skipped_len={skipped_len}",
        flush=True,
    )

    model_kwargs: dict[str, Any] = {
        "device_map": {"": 0},
        "trust_remote_code": False,
        "use_kernels": use_kernels,
    }
    if precision == "qlora4bit":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif precision == "bf16":
        model_kwargs["dtype"] = torch.bfloat16
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.config.use_cache = False

    if precision == "qlora4bit":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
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
    model = get_peft_model(model, lora_cfg)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Train] trainable={trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.3f}%)",
        flush=True,
    )

    ds = CompletionDataset(tokenized)
    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=True,
        collate_fn=lambda b: _collate_fn(b, int(tokenizer.pad_token_id)),
    )

    import bitsandbytes as bnb

    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    steps_per_epoch = math.ceil(len(loader) / grad_accum)
    planned_steps = max_steps if max_steps is not None else steps_per_epoch * epochs
    warmup_steps = max(1, int(0.05 * planned_steps))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=planned_steps
    )

    loss_history: list[dict[str, Any]] = []
    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum_loss = 0.0
    micro_count = 0
    t0 = time.perf_counter()

    with ResourceTracker(device=0) as tr:
        for epoch in range(epochs):
            for batch in loader:
                batch = {k: v.to("cuda:0", non_blocking=True) for k, v in batch.items()}
                loss = compute_completion_only_loss(
                    model,
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                if loss is None:
                    continue
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss detected at step {global_step}: {loss.item()}")
                (loss / grad_accum).backward()
                accum_loss += float(loss.detach().item())
                micro_count += 1

                if micro_count == grad_accum:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    mean_loss = accum_loss / micro_count
                    accum_loss = 0.0
                    micro_count = 0

                    if global_step == 1 or global_step % 10 == 0 or global_step == planned_steps:
                        elapsed = time.perf_counter() - t0
                        sec_per_step = elapsed / max(global_step, 1)
                        eta_min = (planned_steps - global_step) * sec_per_step / 60.0
                        loss_history.append(
                            {"step": global_step, "loss": round(mean_loss, 4), "elapsed_s": round(elapsed, 1)}
                        )
                        print(
                            f"  [step {global_step}/{planned_steps}] loss={mean_loss:.4f} | "
                            f"{sec_per_step:.2f}s/step | ETA={eta_min:.1f}m",
                            flush=True,
                        )
                    if max_steps is not None and global_step >= max_steps:
                        break
            if max_steps is not None and global_step >= max_steps:
                break

        # Flush remaining accumulated gradients when finishing by epoch
        if micro_count > 0 and (max_steps is None or global_step < max_steps):
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            mean_loss = accum_loss / micro_count
            loss_history.append(
                {
                    "step": global_step,
                    "loss": round(mean_loss, 4),
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
            )

    elapsed_s = time.perf_counter() - t0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    adapter_mb = _dir_size_mb(output_dir)

    report: dict[str, Any] = {
        "run_name": run_name,
        "domain": domain,
        "model_id": model_id,
        "precision": precision,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": QWEN35_TEXT_LINEAR_TARGETS,
        "lr": lr,
        "epochs": epochs,
        "grad_accum": grad_accum,
        "max_seq_len": max_seq_len,
        "seed": seed,
        "samples_kept": len(tokenized),
        "samples_skipped_format": skipped_format,
        "samples_skipped_len": skipped_len,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "adapter_dir": str(output_dir),
        "adapter_size_mb": adapter_mb,
        "steps_completed": global_step,
        "elapsed_s": round(elapsed_s, 2),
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
        f"[Train] Done {run_name} in {elapsed_s/60:.1f}m | adapter={adapter_mb} MiB | "
        f"peak_alloc={tr.metrics['peak_torch_allocated_mb']} MiB | log={log_path}",
        flush=True,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Aloca LoRA/QLoRA specialist adapter.")
    parser.add_argument(
        "--domain",
        type=str,
        required=True,
        choices=[*DOMAIN_TRAIN_PATHS.keys(), "universal", "universal_3dom"],
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "qlora4bit"])
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-kernels", action="store_true")
    args = parser.parse_args()

    train_lora(
        domain=args.domain,
        output_dir=args.output_dir,
        run_name=args.run_name,
        model_id=args.model,
        precision=args.precision,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lr=args.lr,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        max_samples=args.max_samples,
        max_steps=args.max_steps,
        seed=args.seed,
        use_kernels=args.use_kernels,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
