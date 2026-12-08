"""Build any model from its config: `build_model(cfg.model, vocab_size)`."""
from __future__ import annotations

from typing import Callable

from torch import nn

from qair.config import ModelConfig
from qair.models.softmax_gpt import build_softmax_gpt

MODELS: dict[str, Callable[[ModelConfig, int], nn.Module]] = {
    "softmax_gpt": build_softmax_gpt,
    # "quantum_gpt" is registered in Phase 3.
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
    return MODELS[cfg.name](cfg, vocab_size)
