"""Stage B synthetic hypothesis suite (CLAUDE.md section 7): our own task generators.

    qair.tasks.core         vocabulary, problems, encodings, splits (shared)
    qair.tasks.retrieval    T1, retrieval (control)
    qair.tasks.elimination  T3, elimination (the main task; version 2)
    qair.tasks.elimination_v1  T3 as first pre-registered: failed the audit, kept for the record
    qair.tasks.audit        the pre-registered shortcut audit (heuristics, a logistic
                            regression on surface features, a 1-layer softmax model)
"""
from __future__ import annotations

from types import ModuleType

from qair.tasks import elimination, elimination_v1, retrieval

TASKS: dict[str, ModuleType] = {m.name: m for m in (retrieval, elimination, elimination_v1)}


def get_task(name: str) -> ModuleType:
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; available: {sorted(TASKS)}")
    return TASKS[name]
