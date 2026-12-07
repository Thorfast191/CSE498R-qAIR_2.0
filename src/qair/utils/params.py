"""Parameter counting in real degrees of freedom (CLAUDE.md section 2).

A complex parameter holds two real numbers (real and imaginary part), but
`Tensor.numel()` counts it once. Every parameter-matching check and every reported
parameter count in this project uses `count_real_params` instead.
"""
from __future__ import annotations

from torch import nn


def count_real_params(module: nn.Module, trainable_only: bool = False) -> int:
    """Number of real degrees of freedom in `module`; complex parameters count twice."""
    return sum(
        p.numel() * (2 if p.is_complex() else 1)
        for p in module.parameters()
        if p.requires_grad or not trainable_only
    )


def relative_gap(n: int, reference: int) -> float:
    """|n − reference| / reference, the quantity the ±1% parameter-match rule bounds."""
    if reference <= 0:
        raise ValueError(f"reference parameter count must be positive, got {reference}")
    return abs(n - reference) / reference
