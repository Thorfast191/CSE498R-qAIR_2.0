"""Checkpoints, RNG state capture and run provenance (CLAUDE.md section 8).

Files in a run folder `checkpoints/<run_name>/`:
    last.pt    full training state, rewritten every `ckpt_every` steps and at the end
    prev.pt    the previous last.pt (fallback if last.pt is missing or unreadable)
    best.pt    model weights + metrics of the best validation evaluation
    config.yaml the resolved config

Every write goes to a temp file first and is moved into place with `os.replace`, so a
session that dies mid-write never leaves a half-written checkpoint under a real name.
All contents are plain tensors, numbers, strings, lists and dicts, so checkpoints load
with `torch.load(weights_only=True)`.
"""
from __future__ import annotations

import os
import platform
import random
import subprocess
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qair.paths import REPO_ROOT


def _mps_available() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def capture_rng() -> dict[str, Any]:
    """Python, NumPy, torch CPU, CUDA and MPS generator states, in weights_only-safe types."""
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [name, keys.tolist(), int(pos), int(has_gauss), float(cached)],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "mps": torch.mps.get_rng_state() if _mps_available() and hasattr(torch.mps, "get_rng_state") else None,
    }


def restore_rng(state: dict[str, Any]) -> None:
    """Inverse of `capture_rng`."""
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if state.get("mps") is not None and _mps_available() and hasattr(torch.mps, "set_rng_state"):
        torch.mps.set_rng_state(state["mps"])


def save_checkpoint(obj: dict[str, Any], path: Path, keep_previous: bool = False) -> None:
    """Atomically write `obj` to `path`; with `keep_previous`, the old file becomes prev.pt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(obj, tmp)
        if keep_previous and path.exists():
            os.replace(path, path.with_name("prev.pt"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load a checkpoint onto the CPU (the trainer moves tensors to the device)."""
    return torch.load(path, map_location="cpu", weights_only=True)


def load_latest(run_dir: Path) -> dict[str, Any] | None:
    """The newest readable training checkpoint (last.pt, else prev.pt), or None."""
    for name in ("last.pt", "prev.pt"):
        path = run_dir / name
        if path.exists():
            try:
                return load_checkpoint(path)
            except Exception as error:  # a truncated file from a killed session
                warnings.warn(f"could not read {path} ({error}); trying the previous checkpoint")
    return None


def git_info() -> dict[str, Any]:
    """Commit hash of the code being run, and whether the working tree had local edits."""
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": "unknown", "dirty": None}


def env_info() -> dict[str, Any]:
    """Exact software and hardware versions, logged with every run."""
    cuda = torch.cuda.is_available()
    mps = _mps_available()
    pref = os.environ.get("QAIR_DEVICE", "").strip().lower()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "mps": mps,
        "gpu": torch.cuda.get_device_name(0) if cuda else ("Apple MPS" if mps and pref in ("mps", "auto") else None),
        "platform": platform.platform(),
    }
