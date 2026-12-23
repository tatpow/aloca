"""Unit tests for B3 merge helpers and universal dataset formatting."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from peft.utils.merge_utils import ties

from src.adapters.merge_adapters import (
    dir_size_mb,
    flatten_saved_adapter,
    merge_ta_cat_layer,
    merge_ties_svd_layer,
)
from src.adapters.train_lora import format_target_text, prepare_training_items


def test_flatten_saved_adapter(tmp_path: Path) -> None:
    parent = tmp_path / "tmp_save"
    nested = parent / "my_adapter"
    nested.mkdir(parents=True)
    (nested / "adapter_config.json").write_text(json.dumps({"r": 16}), encoding="utf-8")
    (nested / "adapter_model.safetensors").write_bytes(b"weights")

    target = tmp_path / "final_adapter"
    flatten_saved_adapter(parent, "my_adapter", target)

    assert not parent.exists()
    assert (target / "adapter_config.json").exists()
    assert (target / "adapter_model.safetensors").exists()
    assert dir_size_mb(target) >= 0.0


def test_merge_ta_cat_layer_exact() -> None:
    torch.manual_seed(0)
    a1, b1 = torch.randn(16, 64), torch.randn(48, 16)
    a2, b2 = torch.randn(16, 64), torch.randn(48, 16)
    scale1, scale2 = 2.0, 2.0
    weights = [0.5, 0.5]

    a_cat, b_cat = merge_ta_cat_layer(a1, b1, scale1, a2, b2, scale2, weights)
    expected = weights[0] * scale1 * (b1 @ a1) + weights[1] * scale2 * (b2 @ a2)
    actual = b_cat @ a_cat

    assert a_cat.shape == (32, 64)
    assert b_cat.shape == (48, 32)
    assert torch.max(torch.abs(actual - expected)).item() < 1e-5


def test_merge_ties_svd_layer_matches_exact_svd() -> None:
    for out_dim, in_dim in [(32, 64), (128, 96)]:
        torch.manual_seed(7)
        a1, b1 = torch.randn(16, in_dim), torch.randn(out_dim, 16)
        a2, b2 = torch.randn(16, in_dim), torch.randn(out_dim, 16)
        scale1, scale2 = 2.0, 2.0
        weights = [0.5, 0.5]

        a_new, b_new = merge_ties_svd_layer(
            a1, b1, scale1, a2, b2, scale2, weights, density=0.5, svd_rank=16, seed=42
        )
        assert a_new.shape == (16, in_dim)
        assert b_new.shape == (out_dim, 16)

        d1 = (b1 @ a1) * scale1
        d2 = (b2 @ a2) * scale2
        dw = ties([d1, d2], torch.tensor(weights), density=0.5, majority_sign_method="total")
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        exact_recon = (u[:, :16] * s[:16]) @ vh[:16, :]
        actual_recon = b_new @ a_new

        rel_err = (torch.linalg.norm(actual_recon - exact_recon) / torch.linalg.norm(exact_recon)).item()
        assert rel_err < 1e-3, f"Mismatch for shape ({out_dim}, {in_dim}): rel_err={rel_err}"


def test_format_target_text_both_domains() -> None:
    sql_out = format_target_text("bird_sql", "SELECT count(*) FROM t;")
    assert sql_out == "```sql\nSELECT count(*) FROM t;\n```"

    tool_out = format_target_text("bfcl_tools", '[get_weather(city="Moscow")]')
    assert tool_out is not None
    assert "<tool_call>" in tool_out
    assert "get_weather" in tool_out
    assert "Moscow" in tool_out

    bio_out = format_target_text("biomed_mcqa", "B", {"explanation": "Atrophy occurs due to prolonged obstruction."})
    assert bio_out == "Atrophy occurs due to prolonged obstruction.\n\nAnswer: B"
    assert format_target_text("biomed_mcqa", "C") == "Answer: C"


def test_prepare_training_items_universal_mix() -> None:
    class _DummyTokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return "\n".join(f"{m['role']}:{m['content']}" for m in messages) + "\nassistant:"

        def encode(self, text, add_special_tokens=False):
            return [1] * max(1, min(64, len(text) // 4 + 1))

    tok = _DummyTokenizer()
    sql_items, _, _ = prepare_training_items("bird_sql", tok, max_seq_len=2048, max_samples=5, seed=42)
    tool_items, _, _ = prepare_training_items("bfcl_tools", tok, max_seq_len=2048, max_samples=5, seed=42)
    univ_items, _, _ = prepare_training_items("universal", tok, max_seq_len=2048, max_samples=5, seed=42)

    assert len(sql_items) == 5
    assert len(tool_items) == 5
    assert len(univ_items) == 10
