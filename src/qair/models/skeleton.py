"""Shared GPT skeleton used by every model (CLAUDE.md section 6).

Token and learned position embeddings (optionally three summed token tables, one per
slot of a (subject, relation, object) item: the Stage B "one fact per position" input),
a stack of pre-LayerNorm blocks
(x + attn(LN(x)), then x + MLP(LN(x))), a final LayerNorm and an output head.
The attention module and the head are plugged in, so the softmax baseline and the
quantum model differ ONLY in those two parts.

Initialisation: GPT-2 style (normal, std 0.02; the MLP output projection scaled by
1/sqrt(2 * n_layers)) is applied to the skeleton's own parts only. The plugged-in
attention modules and heads initialise themselves, so quantum-specific parameters keep
their own initialisation.

Every head returns log-probabilities over the vocabulary, so the loss is always NLL.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

from qair.config import SLOT_SYMBOLS

INIT_STD = 0.02
IGNORE_INDEX = -100


def init_linear(layer: nn.Linear, std: float = INIT_STD) -> None:
    """Normal(0, std) weights and zero bias."""
    nn.init.normal_(layer.weight, mean=0.0, std=std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class MLP(nn.Module):
    """Position-wise feed-forward layer: Linear -> GELU -> Linear.

    `activation="gelu_tanh"` uses GPT-2's tanh approximation of GELU instead of the exact one.
    """

    def __init__(self, d_model: int, hidden: int, n_layers: int, activation: str = "gelu") -> None:
        super().__init__()
        if activation not in ("gelu", "gelu_tanh"):
            raise ValueError(f"unknown activation {activation!r}")
        self.fc = nn.Linear(d_model, hidden)
        self.act = nn.GELU(approximate="tanh" if activation == "gelu_tanh" else "none")
        self.proj = nn.Linear(hidden, d_model)
        init_linear(self.fc)
        init_linear(self.proj, INIT_STD / math.sqrt(2 * n_layers))  # residual projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.act(self.fc(x)))


class Block(nn.Module):
    """Pre-LayerNorm transformer block with a plugged-in attention module."""

    def __init__(self, d_model: int, attention: nn.Module, mlp_hidden: int, n_layers: int,
                 dropout: float, activation: str = "gelu") -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = attention
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, mlp_hidden, n_layers, activation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x)))
        return x + self.drop(self.mlp(self.ln2(x)))


class GPT(nn.Module):
    """Decoder-only transformer with pluggable attention and head.

    Args:
        vocab_size: number of tokens.
        d_model: residual stream width.
        n_layers: number of blocks.
        max_len: number of learned positions (longest input).
        make_attention: called once per layer (with the layer index) to build its attention.
        head: maps (B, T, d_model) to log-probabilities (B, T, vocab_size).
        mlp_hidden: MLP width; None means 4 * d_model.
        dropout: dropout on embeddings and residual branches (0 by default).
        activation: MLP activation, "gelu" or "gelu_tanh".
        input_slots: 1 for token ids of shape (B, T); 3 for items of shape (B, T, 3), each
            (subject, relation, object), embedded as tok[s] + slot_emb[0][r] + (object), so
            (a r b) and (b r a) differ. A tied head shares `tok`.
        slot_symbols: how the object slot embeds a symbol (input_slots=3 only).
            "separate": its own table, slot_emb[1][o]. A symbol then has unrelated vectors
            as a subject (and in the tied head) and as an object.
            "shared": the subject table, turned by a fixed random rotation, tok[o] @ R.T
            (R orthogonal, a buffer: not trained, saved with the model). A symbol keeps one
            vector in every role, and the role is the same linear map for every symbol.
    """

    def __init__(self, vocab_size: int, d_model: int, n_layers: int, max_len: int,
                 make_attention: Callable[[int], nn.Module], head: nn.Module,
                 mlp_hidden: int | None = None, dropout: float = 0.0, activation: str = "gelu",
                 input_slots: int = 1, slot_symbols: str = "separate") -> None:
        super().__init__()
        if input_slots not in (1, 3):
            raise ValueError(f"input_slots must be 1 or 3, got {input_slots}")
        if slot_symbols not in SLOT_SYMBOLS:
            raise ValueError(f"slot_symbols must be one of {SLOT_SYMBOLS}, got {slot_symbols!r}")
        self.vocab_size, self.d_model, self.max_len = vocab_size, d_model, max_len
        self.input_slots = input_slots
        self.shared_objects = input_slots == 3 and slot_symbols == "shared"
        self.tok = nn.Embedding(vocab_size, d_model)
        n_tables = input_slots - 1 - int(self.shared_objects)
        self.slot_emb = nn.ModuleList(nn.Embedding(vocab_size, d_model) for _ in range(n_tables))
        self.pos = nn.Embedding(max_len, d_model)
        for emb in (self.tok, *self.slot_emb, self.pos):
            nn.init.normal_(emb.weight, mean=0.0, std=INIT_STD)
        if self.shared_objects:
            self.register_buffer("object_rotation", nn.init.orthogonal_(torch.empty(d_model, d_model)))
        self.drop = nn.Dropout(dropout)
        hidden = mlp_hidden or 4 * d_model
        self.blocks = nn.ModuleList(
            Block(d_model, make_attention(i), hidden, n_layers, dropout, activation) for i in range(n_layers)
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = head

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                reduction: str = "mean") -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (log-probs of shape (B, T, V), NLL loss or None).

        `targets` are already shifted (see `qair.data.dataset`); -100 marks positions
        without loss. `reduction="sum"` lets the trainer normalise over a whole effective
        batch when it accumulates gradients.
        """
        T = idx.shape[1]
        if T > self.max_len:
            raise ValueError(f"sequence length {T} exceeds max_len {self.max_len}")
        if (idx.dim() == 3) != (self.input_slots == 3) or (idx.dim() == 3 and idx.shape[-1] != 3):
            raise ValueError(f"input of shape {tuple(idx.shape)} does not match input_slots={self.input_slots}")
        x = self.tok(idx[..., 0] if self.input_slots == 3 else idx)
        for slot, emb in enumerate(self.slot_emb, start=1):
            x = x + emb(idx[..., slot])
        if self.shared_objects:
            x = x + self.tok(idx[..., 2]) @ self.object_rotation.T
        x = self.drop(x + self.pos(torch.arange(T, device=idx.device)))
        for block in self.blocks:
            x = block(x)
        logp = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.nll_loss(logp.reshape(-1, logp.shape[-1]).float(), targets.reshape(-1),
                              ignore_index=IGNORE_INDEX, reduction=reduction)
        return logp, loss
