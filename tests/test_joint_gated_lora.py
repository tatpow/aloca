"""Unit tests for Level 3 Joint Gated LoRA hard top-1 routing and load balancing."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from src.adapters.train_joint_gated_lora import (
    JointPromptGate,
    joint_gated_step_loss,
    update_router_bias,
)


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.proj(self.emb(input_ids))
        return SimpleNamespace(last_hidden_state=h)


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.model = _TinyBackbone(vocab=vocab, dim=dim)
        self.lm_head = nn.Linear(dim, vocab)


def test_joint_gated_step_loss_routes_grads_to_gate_and_selected_expert_only() -> None:
    torch.manual_seed(0)
    lm = _TinyLM(vocab=32, dim=16)
    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["proj"])
    pm = get_peft_model(lm, cfg, adapter_name="exp_0")
    pm.add_adapter("exp_1", cfg)
    pm.add_adapter("exp_2", cfg)

    # Break LoRA B=0 symmetry so expert output differs from base on first gradient check
    for name, p in pm.named_parameters():
        if "lora_" in name:
            p.requires_grad = True
            if "lora_B" in name:
                torch.nn.init.normal_(p, mean=0.0, std=0.05)

    gate = JointPromptGate(in_dim=16, hidden_dim=16, num_experts=3, dropout=0.0)
    gate.init_prototypes(torch.eye(3, 16))
    bias = torch.zeros(3)

    input_ids = torch.randint(0, 32, (1, 10))
    attn_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :5] = -100

    loss, k_hat, probs = joint_gated_step_loss(
        peft_model=pm,
        gate=gate,
        router_bias=bias,
        input_ids=input_ids,
        attention_mask=attn_mask,
        labels=labels,
        gumbel_scale=0.0,
    )
    assert loss is not None and k_hat in (0, 1, 2) and probs is not None
    assert torch.isfinite(loss)
    loss.backward()

    # Gate receives finite non-zero gradient
    gate_grad = sum(p.grad.abs().sum().item() for p in gate.parameters() if p.grad is not None)
    assert gate_grad > 0.0

    # ONLY the selected expert receives non-zero gradient
    for k in range(3):
        exp_grad = sum(
            p.grad.abs().sum().item()
            for n, p in pm.named_parameters()
            if f"exp_{k}" in n and p.grad is not None
        )
        if k == k_hat:
            assert exp_grad > 0.0, f"Selected expert exp_{k} had zero grad"
        else:
            assert exp_grad == 0.0, f"Inactive expert exp_{k} unexpectedly had grad={exp_grad}"


def test_update_router_bias_balances() -> None:
    bias = torch.zeros(3)
    update_router_bias(bias, [16, 0, 0], bias_lr=0.1, clip_val=2.0)
    assert float(bias[0]) < 0.0
    assert float(bias[1]) > 0.0
    assert float(bias[2]) > 0.0
