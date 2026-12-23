"""Resumable, profiled evaluation runner for Aloca baselines and adapters."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Default HF cache inside workspace models/ directory (gitignored, stays on D:)
if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str((Path.cwd() / "models" / "hf_cache").resolve())

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.data.schemas import read_jsonl
from src.eval.bfcl_grader import grade_bfcl_single_turn, grade_mixed_b_compositional
from src.eval.ood_grader import grade_instruction_following, grade_mmlu_pro
from src.eval.sql_grader import grade_bird_sql
from src.profiling.resources import ResourceTracker, save_run_log

SLICE_SPECS: dict[str, tuple[Path, int]] = {
    "bird_mini_dev": (Path("data/processed/bird_sql/test_mini_dev.jsonl"), 256),
    "bird_dev": (Path("data/processed/bird_sql/test_dev.jsonl"), 256),
    "bird_dev_330": (Path("data/processed/eval_subsets/bird_dev_330.jsonl"), 256),
    "bfcl_single_turn": (Path("data/processed/bfcl_tools/test_single_turn.jsonl"), 256),
    "bfcl_single_turn_strat": (Path("data/processed/eval_subsets/bfcl_single_turn_strat.jsonl"), 256),
    "biomed_mcqa_400": (Path("data/processed/biomed_mcqa/test_400.jsonl"), 256),
    "mmlu_pro_420": (Path("data/processed/ood/test_mmlu_pro_420.jsonl"), 512),
    "mmlu_pro_140": (Path("data/processed/eval_subsets/mmlu_pro_140.jsonl"), 512),
    "ifeval": (Path("data/processed/ood/test_ifeval.jsonl"), 512),
    "ifeval_200": (Path("data/processed/eval_subsets/ifeval_200.jsonl"), 512),
    "mixed_a": (Path("data/processed/mixed/mixed_a.jsonl"), 256),
    "mixed_b": (Path("data/processed/mixed/mixed_b.jsonl"), 256),
}

PREDS_ROOT = Path("results/preds")
MAX_BATCH_CHARS = 14000


def load_model_and_tokenizer(
    model_id: str,
    load_in_4bit: bool = False,
    adapter_path: str | None = None,
    use_kernels: bool = True,
) -> tuple[Any, Any]:
    """Load text-only CausalLM backbone (dropping Vision Encoder) and optional PEFT adapter."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    kwargs: dict[str, Any] = {
        "device_map": {"": 0},
        "trust_remote_code": False,
        "use_kernels": use_kernels,
    }
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kwargs["dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    if adapter_path:
        from peft import PeftModel

        # Parallel branch mode (no merge_and_unload) for numerically clean hot-swap
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def _format_prompt(tokenizer: Any, system_prompt: str, user_prompt: str, enable_thinking: bool) -> str:
    messages: list[dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_prompt})
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _grade_sample(slice_name: str, row: dict[str, Any], pred_text: str, model_name: str) -> dict[str, Any]:
    if slice_name in {"bird_mini_dev", "bird_dev", "bird_dev_330"}:
        return grade_bird_sql(
            db_path=Path(row["metadata"]["db_path"]),
            pred_text=pred_text,
            gold_sql=str(row["reference"]),
        )
    if slice_name in {"bfcl_single_turn", "bfcl_single_turn_strat"}:
        return grade_bfcl_single_turn(
            model_output=pred_text,
            func_descriptions=row["metadata"]["functions"],
            possible_answer=row["reference"],
            test_category=row["metadata"]["test_category"],
            model_name=model_name,
        )
    if slice_name in {"mmlu_pro_420", "mmlu_pro_140", "biomed_mcqa_400"}:
        return grade_mmlu_pro(model_output=pred_text, gold_letter=str(row["reference"]))
    if slice_name in {"ifeval", "ifeval_200"}:
        ref = row["reference"]
        return grade_instruction_following(
            model_output=pred_text,
            instruction_id_list=ref["instruction_id_list"],
            kwargs_list=ref["kwargs"],
        )
    if slice_name == "mixed_a":
        true_skill = row["metadata"]["true_skill"]
        if true_skill == "bird_sql":
            return grade_bird_sql(
                db_path=Path(row["metadata"]["db_path"]),
                pred_text=pred_text,
                gold_sql=str(row["reference"]),
            )
        if true_skill == "bfcl_tools":
            return grade_bfcl_single_turn(
                model_output=pred_text,
                func_descriptions=row["metadata"]["functions"],
                possible_answer=row["reference"],
                test_category=row["metadata"]["test_category"],
                model_name=model_name,
            )
        return grade_mmlu_pro(model_output=pred_text, gold_letter=str(row["reference"]))
    if slice_name == "mixed_b":
        return grade_mixed_b_compositional(
            db_path=Path(row["metadata"]["db_path"]),
            model_output=pred_text,
            expected_db_id=row["metadata"]["db_id"],
            gold_sql=str(row["reference"]),
        )
    raise ValueError(f"Unknown slice: {slice_name}")


def _load_completed_ids(pred_path: Path) -> tuple[set[str], list[dict[str, Any]]]:
    if not pred_path.exists():
        return set(), []
    rows = read_jsonl(pred_path)
    return {str(r["id"]) for r in rows}, rows


def _summarize_slice(rows: list[dict[str, Any]], elapsed_s: float, total_new_tokens: int) -> dict[str, Any]:
    n = len(rows)
    passed = sum(int(r["passed"]) for r in rows)
    think_tags = sum(1 for r in rows if "<think>" in str(r.get("pred_text", "")))
    out: dict[str, Any] = {
        "n": n,
        "passed": passed,
        "accuracy": round(passed / max(n, 1), 4),
        "think_tag_count": think_tags,
        "new_tokens_this_run": total_new_tokens,
        "elapsed_s_this_run": round(elapsed_s, 2),
        "tok_per_sec": round(total_new_tokens / max(elapsed_s, 1e-6), 2),
        "sec_per_sample": round(elapsed_s / max(n, 1), 3),
    }
    if any("ast_passed" in r for r in rows):
        out["ast_accuracy"] = round(sum(int(r.get("ast_passed", 0)) for r in rows) / max(n, 1), 4)
        out["sql_accuracy"] = round(sum(int(r.get("sql_passed", 0)) for r in rows) / max(n, 1), 4)
    return out


def run_eval(
    run_id: str,
    model_id: str,
    slices: list[str],
    batch_size: int = 8,
    limit: int | None = None,
    enable_thinking: bool = False,
    load_in_4bit: bool = False,
    adapter_path: str | None = None,
    use_kernels: bool = True,
) -> dict[str, Any]:
    """Run resumable evaluation across requested slices and save JSON summary."""
    print(f"[Aloca Eval] run_id={run_id} | model={model_id} | 4bit={load_in_4bit} | thinking={enable_thinking} | kernels={use_kernels}", flush=True)
    print(f"[Aloca Eval] HF_HOME={os.environ['HF_HOME']}", flush=True)

    load_t0 = time.perf_counter()
    with ResourceTracker(device=0) as load_tr:
        model, tokenizer = load_model_and_tokenizer(
            model_id=model_id,
            load_in_4bit=load_in_4bit,
            adapter_path=adapter_path,
            use_kernels=use_kernels,
        )
    load_s = time.perf_counter() - load_t0
    print(
        f"[Aloca Eval] Loaded in {load_s:.1f}s | "
        f"torch_alloc={load_tr.metrics['peak_torch_allocated_mb']} MiB | "
        f"nvml_pid={load_tr.metrics['process_nvml_end_mb']} MiB",
        flush=True,
    )

    pred_dir = PREDS_ROOT / run_id
    pred_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path("results") / f"{run_id}_summary.json"

    slice_summaries: dict[str, Any] = {}
    if summary_path.exists():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        slice_summaries = dict(prev.get("slices", {}))

    global_peak_alloc = load_tr.metrics["peak_torch_allocated_mb"] or 0.0
    global_peak_reserved = load_tr.metrics["peak_torch_reserved_mb"] or 0.0
    global_nvml_pid = load_tr.metrics["process_nvml_end_mb"] or 0.0

    for slice_name in slices:
        if slice_name not in SLICE_SPECS:
            raise ValueError(f"Unsupported slice '{slice_name}'. Choose from {list(SLICE_SPECS)}")
        data_path, max_new_tokens = SLICE_SPECS[slice_name]
        all_rows = read_jsonl(data_path)
        if limit is not None:
            all_rows = all_rows[:limit]

        pred_path = pred_dir / f"{slice_name}.jsonl"
        done_ids, done_rows = _load_completed_ids(pred_path)
        todo = [r for r in all_rows if str(r["id"]) not in done_ids]
        # Sort by prompt length to minimize wasted left-padding inside each batch
        todo.sort(key=lambda r: len(str(r.get("prompt", ""))))

        print(f"\n[Slice] {slice_name}: total={len(all_rows)} | done={len(done_ids)} | todo={len(todo)} | bs={batch_size} | max_new={max_new_tokens}", flush=True)

        total_new_tokens = 0
        slice_t0 = time.perf_counter()

        if todo:
            with pred_path.open("a", encoding="utf-8") as fh, ResourceTracker(device=0) as slice_tr:
                for start in range(0, len(todo), batch_size):
                    batch = todo[start : start + batch_size]
                    max_prompt_len = max(len(str(r.get("prompt", ""))) for r in batch)
                    if len(batch) > 1:
                        sub_bs = max(1, min(len(batch), MAX_BATCH_CHARS // max(1, max_prompt_len)))
                    else:
                        sub_bs = 1
                    sub_batches = [batch[i : i + sub_bs] for i in range(0, len(batch), sub_bs)]
                    if sub_bs < len(batch):
                        print(
                            f"  [{slice_name}] Batch max_len={max_prompt_len} chars; "
                            f"capping sub_bs={sub_bs} (budget={MAX_BATCH_CHARS})",
                            flush=True,
                        )

                    for sub_batch in sub_batches:
                        prompts = [
                            _format_prompt(
                                tokenizer=tokenizer,
                                system_prompt=str(r.get("system_prompt", "")),
                                user_prompt=str(r["prompt"]),
                                enable_thinking=enable_thinking,
                            )
                            for r in sub_batch
                        ]
                        inputs = tokenizer(
                            prompts,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=4096,
                        ).to("cuda:0")
                        input_len = inputs["input_ids"].shape[1]

                        with torch.inference_mode():
                            outputs = model.generate(
                                **inputs,
                                max_new_tokens=max_new_tokens,
                                do_sample=False,
                                temperature=None,
                                top_p=None,
                                top_k=None,
                                pad_token_id=tokenizer.pad_token_id,
                                eos_token_id=tokenizer.eos_token_id,
                            )

                        for idx, row in enumerate(sub_batch):
                            gen_ids = outputs[idx, input_len:]
                            # Strip trailing pad tokens for accurate generated-token count
                            non_pad = (gen_ids != tokenizer.pad_token_id).sum().item()
                            total_new_tokens += int(non_pad)
                            pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                            grade = _grade_sample(slice_name, row, pred_text, model_name=model_id)
                            rec: dict[str, Any] = {
                                "id": str(row["id"]),
                                "passed": int(grade["passed"]),
                                "error": grade.get("error"),
                                "gen_tokens": int(non_pad),
                                "pred_text": pred_text,
                            }
                            if "ast_passed" in grade:
                                rec["ast_passed"] = int(grade["ast_passed"])
                                rec["sql_passed"] = int(grade["sql_passed"])
                            if slice_name == "mixed_a":
                                rec["true_skill"] = row["metadata"]["true_skill"]
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            done_rows.append(rec)
                        fh.flush()
                        del inputs, outputs
                        if sub_bs < len(batch) or max_prompt_len > 3500:
                            torch.cuda.empty_cache()

                    processed = min(start + batch_size, len(todo))
                    elapsed = time.perf_counter() - slice_t0
                    tps = total_new_tokens / max(elapsed, 1e-6)
                    if processed == len(todo) or (processed // batch_size) % 5 == 0:
                        print(f"  [{slice_name}] {processed}/{len(todo)} | elapsed={elapsed:.1f}s | {tps:.1f} tok/s", flush=True)

            global_peak_alloc = max(global_peak_alloc, slice_tr.metrics["peak_torch_allocated_mb"] or 0.0)
            global_peak_reserved = max(global_peak_reserved, slice_tr.metrics["peak_torch_reserved_mb"] or 0.0)
            global_nvml_pid = max(global_nvml_pid, slice_tr.metrics["process_nvml_end_mb"] or 0.0)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        elapsed_s = time.perf_counter() - slice_t0
        summary = _summarize_slice(done_rows, elapsed_s=elapsed_s, total_new_tokens=total_new_tokens)
        slice_summaries[slice_name] = summary
        print(
            f"  => {slice_name}: acc={summary['accuracy']*100:.2f}% ({summary['passed']}/{summary['n']}) "
            f"| tok/s={summary['tok_per_sec']} | think_tags={summary['think_tag_count']}",
            flush=True,
        )

        # Persist summary incrementally after every slice
        report = {
            "run_id": run_id,
            "model_id": model_id,
            "load_in_4bit": load_in_4bit,
            "adapter_path": adapter_path,
            "enable_thinking": enable_thinking,
            "batch_size": batch_size,
            "limit": limit,
            "model_load_s": round(load_s, 2),
            "vram": {
                "peak_torch_allocated_mb": round(global_peak_alloc, 2),
                "peak_torch_reserved_mb": round(global_peak_reserved, 2),
                "peak_process_nvml_mb": round(global_nvml_pid, 2),
            },
            "slices": slice_summaries,
        }
        save_run_log(summary_path, report)

    print(f"\n[Aloca Eval] Saved summary to {summary_path}", flush=True)
    return slice_summaries


def main() -> int:
    parser = argparse.ArgumentParser(description="Run resumable Aloca evaluation on Qwen3.5.")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument(
        "--slices",
        nargs="+",
        default=["bird_mini_dev", "mmlu_pro_420", "mixed_a", "mixed_b"],
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--no-kernels", action="store_true")
    args = parser.parse_args()

    run_eval(
        run_id=args.run_id,
        model_id=args.model,
        slices=args.slices,
        batch_size=args.batch_size,
        limit=args.limit,
        enable_thinking=args.enable_thinking,
        load_in_4bit=args.load_in_4bit,
        adapter_path=args.adapter_path,
        use_kernels=not args.no_kernels,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
