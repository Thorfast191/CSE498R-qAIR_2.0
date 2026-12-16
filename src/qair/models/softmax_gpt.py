"""Softmax-attention GPT baseline (B1, B2, A5), built on the shared skeleton.

Attention logits are β_h · q·k / √d_head with a learnable per-head temperature
β_h = exp(s_h), s_h = 0 at initialisation (CLAUDE.md section 6: every attention variant
gets a learnable per-head sharpness/temperature). The output head is a plain Linear
layer followed by log-softmax; with `model.tie_embeddings` its weight is the input
embedding matrix and it has no bias, as in GPT-2 (Zhu et al.'s code uses GPT-2).

`model.early_collapse` gives A7c, the classical twin of A7: after attention, each head's
output vector keeps only its largest-magnitude coordinate, set to +-1 (straight-through).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from qair.config import ModelConfig
from qair.layers.collapse import collapse_top1
from qair.models.skeleton import GPT, INIT_STD, init_linear


class SoftmaxAttention(nn.Module):
    """Causal multi-head softmax attention with a learnable per-head temperature
    (and, for A7c, a top-1 collapse of each head's output)."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int, dropout: float = 0.0,
                 early_collapse: bool = False) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        self.n_heads, self.d_head, self.dropout = n_heads, d_model // n_heads, dropout
        self.early_collapse = early_collapse
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.log_temperature = nn.Parameter(torch.zeros(n_heads))  # β = exp(0) = 1
        init_linear(self.qkv)
        init_linear(self.proj, INIT_STD / math.sqrt(2 * n_layers))  # residual projection

    def temperature(self) -> torch.Tensor:
        """Per-head β = exp(s), always positive."""
        return self.log_temperature.exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q = q * self.temperature().view(1, -1, 1, 1).to(q.dtype)  # β · q·k / √d_head
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        if self.early_collapse:                                   # A7c: (B, H, T, d_head) per head
            y = collapse_top1(y)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class LinearHead(nn.Module):
    """Linear layer + log-softmax over the vocabulary (computed in fp32)."""

    def __init__(self, d_model: int, vocab_size: int, bias: bool = True) -> None:
        super().__init__()
        self.out = nn.Linear(d_model, vocab_size, bias=bias)
        init_linear(self.out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.out(x).float(), dim=-1)


def build_softmax_gpt(cfg: ModelConfig, vocab_size: int) -> GPT:
    """The softmax baseline at the configured width (d_model = n_heads * 2**n_qubits).

    With `cfg.tie_embeddings`, the head has no bias and shares its weight with the token
    embedding (one parameter, counted once), initialised like the embedding (normal, 0.02).
    """
    model = GPT(
        vocab_size=vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        max_len=cfg.max_len,
        make_attention=lambda _: SoftmaxAttention(cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.dropout,
                                                  cfg.early_collapse),
        head=LinearHead(cfg.d_model, vocab_size, bias=not cfg.tie_embeddings),
        mlp_hidden=cfg.mlp_hidden,
        dropout=cfg.dropout,
        activation=cfg.activation,
        input_slots=cfg.input_slots,
        slot_symbols=cfg.slot_symbols,
    )
    if cfg.tie_embeddings:
        model.head.out.weight = model.tok.weight
    return model
