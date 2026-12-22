"""Unit tests for LoRA target normalization and completion-only label masking."""

from __future__ import annotations

import json

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.adapters.train_lora import (
    compute_completion_only_loss,
    format_target_text,
    tokenize_completion_only,
)


class _FakeTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        parts = [f"{m['role']}:{m['content']}" for m in messages]
        return "|".join(parts) + "|assistant:"

    def encode(self, text, add_special_tokens=False):
        return [idx + 1 for idx, _ in enumerate(text.split())]


def test_format_target_text_sql_and_tools() -> None:
    sql_t = format_target_text("bird_sql", "SELECT 1")
    assert sql_t == "```sql\nSELECT 1\n```"

    fc_t = format_target_text("bfcl_tools", '[get_weather(city="Moscow")]')
    assert fc_t is not None and fc_t.startswith("<tool_call>") and fc_t.endswith("</tool_call>")
    payload = json.loads(fc_t.removeprefix("<tool_call>").removesuffix("</tool_call>"))
    assert payload == {"name": "get_weather", "arguments": {"city": "Moscow"}}

    # Malformed bracket call is skipped
    assert format_target_text("bfcl_tools", "[Broken Name With Spaces(x=1)]") is None

    # Genuine refusal is preserved for abstention training
    refusal = format_target_text("bfcl_tools", "I cannot answer because no matching tool is available.")
    assert refusal == "I cannot answer because no matching tool is available."


def test_tokenize_completion_only_masks_prompt() -> None:
    tok = _FakeTokenizer()
    out = tokenize_completion_only(
        tokenizer=tok,
        system_prompt="sys",
        user_prompt="hello world test",
        target_text="answer one two three four",
        max_seq_len=64,
    )
    assert out is not None
    assert out["labels"][0] == -100
    assert out["labels"][-1] == tok.eos_token_id
    assert len(out["input_ids"]) == len(out["labels"]) == len(out["attention_mask"])


def test_compute_completion_only_loss_matches_full_ce() -> None:
    torch.manual_seed(0)
    vocab, hidden_dim = 32, 16

    class _DummyBase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden_dim)
            self.lm_head = nn.Linear(hidden_dim, vocab, bias=False)

        def model(self, input_ids, attention_mask=None, use_cache=False):
            return SimpleNamespace(last_hidden_state=self.emb(input_ids))

    base = _DummyBase()
    input_ids = torch.randint(0, vocab, (2, 10))
    attn = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :6] = -100

    fast_loss = compute_completion_only_loss(base, input_ids, attn, labels)
    assert fast_loss is not None

    full_logits = base.lm_head(base.emb(input_ids))[:, :-1, :].float()
    ref_loss = F.cross_entropy(full_logits.reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100)
    assert torch.allclose(fast_loss, ref_loss, atol=1e-5)
