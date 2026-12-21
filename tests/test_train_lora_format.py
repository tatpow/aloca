"""Unit tests for LoRA target normalization and completion-only label masking."""

from __future__ import annotations

import json

from src.adapters.train_lora import format_target_text, tokenize_completion_only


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
