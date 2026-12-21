"""Seeding and determinism for reproducible runs (CLAUDE.md section 8)."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and torch, and optionally ask torch for deterministic kernels.

    `torch.manual_seed` seeds the CPU and every CUDA device. With `deterministic=True`:
    - cuDNN picks deterministic algorithms and stops auto-tuning (`benchmark=False`);
    - `CUBLAS_WORKSPACE_CONFIG` is set, which deterministic cuBLAS needs. It only takes
      effect if set before the first CUDA call, so call `set_seed` at the start of a run;
    - `torch.use_deterministic_algorithms(True, warn_only=True)`: ops that have no
      deterministic implementation emit a warning instead of crashing the run.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
