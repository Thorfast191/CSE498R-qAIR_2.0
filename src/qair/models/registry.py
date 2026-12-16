"""Build any model from its config: `build_model(cfg.model, vocab_size)`.

Parameter matching (CLAUDE.md section 7): a softmax config with
`match_params_to: quantum_gpt` (A5, A7c) gets the MLP width that brings its real-DOF count
closest to Q1-circuit's at the same shape (n_qubits, heads, layers, vocab), computed here
when the model is built, so the match holds at any n_qubits.
"""
from __future__ import annotations

import dataclasses
from typing import Callable

from torch import nn

from qair.config import ModelConfig
from qair.models.quantum_gpt import build_quantum_gpt
from qair.models.softmax_gpt import build_softmax_gpt
from qair.utils.params import count_real_params

MODELS: dict[str, Callable[[ModelConfig, int], nn.Module]] = {
    "softmax_gpt": build_softmax_gpt,
    "quantum_gpt": build_quantum_gpt,
}


def build_model(cfg: ModelConfig, vocab_size: int) -> nn.Module:
    """Instantiate the model named `cfg.name`.

    Raises:
        ValueError: for an unknown model name, or think steps on a model without them.
    """
    if cfg.name not in MODELS:
        raise ValueError(f"unknown model {cfg.name!r}; available: {sorted(MODELS)}")
    if cfg.think_steps and cfg.name == "softmax_gpt":
        raise ValueError("model.think_steps must be 0 for softmax_gpt")
    if cfg.match_params_to:
        cfg = dataclasses.replace(cfg, mlp_hidden=matched_mlp_hidden(cfg, vocab_size), match_params_to=None)
    return MODELS[cfg.name](cfg, vocab_size)


def reference_config(cfg: ModelConfig) -> ModelConfig:
    """The model a `match_params_to` config is matched to: that model at the same shape
    (n_qubits, heads, layers, positions, activation, dropout) with every other model setting
    at its default, i.e. Q1-circuit as configured in `configs/experiments/Q1_circuit.yaml`
    (a test checks the two agree)."""
    if cfg.match_params_to is None:
        raise ValueError("cfg.match_params_to is not set")
    return dataclasses.replace(ModelConfig(), name=cfg.match_params_to, n_qubits=cfg.n_qubits,
                               n_heads=cfg.n_heads, n_layers=cfg.n_layers, max_len=cfg.max_len,
                               activation=cfg.activation, dropout=cfg.dropout,
                               tie_embeddings=cfg.tie_embeddings,   # used only with a softmax head
                               input_slots=cfg.input_slots, slot_symbols=cfg.slot_symbols)


def matched_mlp_hidden(cfg: ModelConfig, vocab_size: int) -> int:
    """MLP width of a `match_params_to` config (see `reference_config`)."""
    target = count_real_params(build_model(reference_config(cfg), vocab_size))
    return match_mlp_hidden(dataclasses.replace(cfg, match_params_to=None), vocab_size, target)


def match_mlp_hidden(cfg: ModelConfig, vocab_size: int, target_params: int) -> int:
    """The MLP hidden width that brings the model's real-DOF count closest to `target_params`.

    Used for A5, the parameter-matched softmax baseline: everything else (width, heads,
    layers, vocab) stays as in `cfg`, only `mlp_hidden` changes, wider or narrower. The
    real-DOF count is linear in the hidden width, so two probe builds (widths 1 and 2) give
    its offset and slope without any hand-written formula that could drift from the code.

    Raises:
        ValueError: if even a width of 1 has more parameters than `target_params`.
    """
    def count(hidden: int) -> int:
        return count_real_params(build_model(dataclasses.replace(cfg, mlp_hidden=hidden), vocab_size))

    one, two = count(1), count(2)
    slope, offset = two - one, one - (two - one)
    hidden = round((target_params - offset) / slope)
    if hidden < 1:
        raise ValueError(f"cannot reach {target_params:,} real parameters by resizing the MLP: "
                         f"the model has {one:,} with a hidden width of 1")
    return hidden
