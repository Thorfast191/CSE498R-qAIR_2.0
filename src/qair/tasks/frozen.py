"""Frozen Stage B tasks, and the guard that enforces them (CLAUDE.md section 7).

Pre-registered order: shortcut audit, then calibration on A5 (seeds 900-902), then the
generators are frozen and their hash recorded; no Q1 run happens before that. The Stage B
trainer calls `check` before it builds a model:
  - smoke runs (exp_id "smoke...") always run (CPU checks, never reported);
  - calibration seeds run only A5 (softmax_gpt matched to quantum_gpt);
  - diagnostic runs (exp_id "diag...", `qair.tasks.diagnose`, 2026-12-17) run only A5, on
    the diagnostic seeds; never reported as results;
  - every other run needs its task in `FROZEN`, and must use the frozen lr, knobs and
    layout on a suite with the frozen fingerprint.

`FROZEN` is filled in once calibration is approved, in the same commit that records the
calibration and the hashes in CLAUDE.md.
"""
from __future__ import annotations

from typing import Any

CALIBRATION_SEEDS = (900, 901, 902)
DIAGNOSTIC_SEEDS = (990, 991, 992)

# task -> {"fingerprint": suite hash, "lr": float, "task_knobs": dict, "layout": str}
FROZEN: dict[str, dict[str, Any]] = {}


class NotFrozenError(RuntimeError):
    """Raised for a Stage B run that the pre-registered order does not allow yet."""


def is_calibration_model(cfg: Any) -> bool:
    m = cfg.model
    return m.name == "softmax_gpt" and m.match_params_to == "quantum_gpt" and not m.early_collapse


def check(cfg: Any, fingerprint: str) -> None:
    """Raise `NotFrozenError` unless `cfg` may run now (see the module docstring)."""
    if cfg.exp_id.startswith("smoke"):
        return
    if cfg.exp_id.startswith("diag"):
        if not is_calibration_model(cfg) or cfg.seed not in DIAGNOSTIC_SEEDS:
            raise NotFrozenError(f"diagnostic runs are A5 on seeds {DIAGNOSTIC_SEEDS} only "
                                 f"(got {cfg.model.name}, seed {cfg.seed})")
        return
    if cfg.seed in DIAGNOSTIC_SEEDS:
        raise NotFrozenError(f"seeds {DIAGNOSTIC_SEEDS} are diagnostic seeds (exp_id diag...)")
    task = cfg.data.name
    if cfg.seed in CALIBRATION_SEEDS:
        if not is_calibration_model(cfg):
            raise NotFrozenError(f"seeds {CALIBRATION_SEEDS} are calibration seeds: A5 only "
                                 f"(got {cfg.model.name}, exp_id {cfg.exp_id})")
        return
    frozen = FROZEN.get(task)
    if frozen is None:
        raise NotFrozenError(f"task {task} is not frozen yet: only A5 calibration runs (seeds "
                             f"{CALIBRATION_SEEDS}) and smoke runs may run until calibration is approved "
                             "(CLAUDE.md section 7, amendment A-5)")
    actual = {"fingerprint": fingerprint, "lr": cfg.train.lr, "task_knobs": dict(cfg.data.task_knobs),
              "layout": cfg.data.layout}
    wrong = [f"{key}: {actual[key]!r} (frozen: {frozen[key]!r})" for key in actual if actual[key] != frozen[key]]
    if wrong:
        raise NotFrozenError(f"task {task} is frozen with other settings: " + "; ".join(wrong))
