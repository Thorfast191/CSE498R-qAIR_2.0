"""Quantum-inspired GPT (Q1-circuit and its ablations), built on the shared skeleton.

The model is the softmax baseline's skeleton (the same embeddings, positions, pre-LN
blocks, MLP, LayerNorm, dropout and training code) with two parts swapped
(CLAUDE.md section 6):
  attention: `InterferenceAttention` (complex encoding, circuit or dense unitary gates,
             Born-normalised complex coefficients with per-head sharpness, coherent or
             incoherent mixing, Pauli or [Re, Im] measurement, optional early collapse);
  head:      the softmax baseline's own head (tied to the token embedding with
             tie_embeddings), so the model differs from the baseline in the attention only
             (decision D2, 2026-12-13); with born_head=true, `BornHead`,
             p(y) = |<y|psi>|^2 / sum_y (an optional P3 variant).
Everything is an exact classical simulation in complex fp32 arithmetic ("quantum-inspired").

The attention's output projection (the measurement Linear) gets the same residual
initialisation as the softmax baseline's (normal, 0.02 / sqrt(2 n_layers)); the
quantum-specific parameters keep their own initialisation.

`attention_stats` reports per-layer diagnostics (sharpness beta, attention entropy, the
norm after mixing) for the training log.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from qair.config import ModelConfig
from qair.layers.quantum_block import BornHead, InterferenceAttention
from qair.models.skeleton import GPT, INIT_STD
from qair.models.softmax_gpt import LinearHead


def build_quantum_gpt(cfg: ModelConfig, vocab_size: int) -> GPT:
    """The interference-attention model at the configured width (d_model = n_heads * 2**n_qubits).

    Raises:
        NotImplementedError: for latent think steps (Phase 3b).
    """
    if cfg.think_steps:
        raise NotImplementedError("latent think steps (Q1-think) arrive in Phase 3b")

    def make_attention(_: int) -> InterferenceAttention:
        return InterferenceAttention(
            cfg.d_model, cfg.n_heads, use_phase=cfg.use_phase, use_unitary=cfg.use_unitary, norm=cfg.norm,
            gate_type=cfg.gate_type, circuit_layers=cfg.circuit_layers, coeff_phase=cfg.coeff_phase,
            mixing=cfg.mixing, readout=cfg.readout, pauli_order=cfg.pauli_order,
            early_collapse=cfg.early_collapse, dropout=cfg.dropout,
            out_init_std=INIT_STD / math.sqrt(2 * cfg.n_layers), encoding=cfg.encoding,
        )

    tied = not cfg.born_head and cfg.tie_embeddings
    head = (BornHead(cfg.d_model, vocab_size) if cfg.born_head
            else LinearHead(cfg.d_model, vocab_size, bias=not tied))
    model = GPT(
        vocab_size=vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        max_len=cfg.max_len,
        make_attention=make_attention,
        head=head,
        mlp_hidden=cfg.mlp_hidden,
        dropout=cfg.dropout,
        activation=cfg.activation,
        input_slots=cfg.input_slots,
        slot_symbols=cfg.slot_symbols,
    )
    if tied:                                   # as in softmax_gpt: one shared matrix, counted once
        model.head.out.weight = model.tok.weight
    return model


def interference_layers(model: nn.Module) -> list[InterferenceAttention]:
    """The model's interference-attention modules, in layer order (empty for baselines)."""
    return [m for m in model.modules() if isinstance(m, InterferenceAttention)]


@torch.no_grad()
def attention_stats(model: nn.Module, input_ids: torch.Tensor, pad_id: int | None = 0) -> dict[str, float]:
    """Per-layer diagnostics of one forward pass in eval mode (no dropout, so no RNG is
    used and resuming stays exact). Empty for models without interference attention.

    When `pad_id` is not None, positions equal to `pad_id` are excluded from the
    averages (`record_mask`).

    Keys per layer l: `l{l}_beta_min`, `l{l}_beta_max` (sharpness over heads),
    `l{l}_entropy` (mean attention entropy as a fraction of uniform, 1 = flat) and
    `l{l}_norm2` (mean ||out||^2 after mixing: below 1 = net cancellation).
    """
    layers = interference_layers(model)
    if not layers:
        return {}
    valid_mask = None
    if pad_id is not None:
        valid_mask = (input_ids != pad_id).any(-1) if input_ids.dim() == 3 else (input_ids != pad_id)
    was_training = model.training
    model.eval()
    for layer in layers:
        layer.record_stats = True
        layer.record_mask = valid_mask
    try:
        model(input_ids)
    finally:
        for layer in layers:
            layer.record_stats = False
            layer.record_mask = None
        model.train(was_training)
    stats: dict[str, float] = {}
    for i, layer in enumerate(layers):
        s = layer.last_stats
        stats.update({f"l{i}_beta_min": float(s["beta"].min()), f"l{i}_beta_max": float(s["beta"].max()),
                      f"l{i}_entropy": float(s["entropy_frac"].mean()), f"l{i}_norm2": float(s["norm2"].mean())})
    return stats
