"""Hard top-1 collapse with a straight-through gradient (A7 and its classical twin A7c).

CLAUDE.md section 6: after every layer, each head's state is projected onto its single
largest basis component, renormalised to modulus 1 (as in a physical collapse) and keeps
its phase (complex states) or its sign (real vectors, A7c on the softmax GPT). The
gradient passes straight through, as if no collapse had happened.
"""
from __future__ import annotations

import torch


def collapse_top1(state: torch.Tensor) -> torch.Tensor:
    """Collapse the last dimension of `state` (real or complex) to one basis vector.

    Forward: zeros everywhere except at the largest-|component| index, which becomes
    component / |component| (its phase or sign, modulus 1; an all-zero state stays zero).
    Backward: the identity (straight-through estimator).
    """
    with torch.no_grad():
        index = state.abs().argmax(-1, keepdim=True)
        picked = state.gather(-1, index)
        unit = picked / picked.abs().clamp_min(1e-30)
        collapsed = torch.zeros_like(state).scatter(-1, index, unit)
    return state + (collapsed - state.detach())
