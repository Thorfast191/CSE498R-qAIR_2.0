"""The pre-flight toy task must be what it claims: associative recall with a unique answer."""
from __future__ import annotations

import importlib.util
import sys

import pytest
import torch

from qair.paths import REPO_ROOT

spec = importlib.util.spec_from_file_location("preflight", REPO_ROOT / "scripts" / "preflight_retrieval.py")
preflight = importlib.util.module_from_spec(spec)
sys.modules["preflight"] = preflight            # dataclasses look their module up here
spec.loader.exec_module(preflight)


@pytest.mark.parametrize("kind", ["recall", "induction"])
def test_sequences_have_distinct_keys_and_the_queried_value_as_target(kind: str) -> None:
    task = preflight.Task(n_pairs=6, n_keys=10, n_values=5, kind=kind)
    ids, targets = task.sample(200, torch.Generator().manual_seed(0))
    assert ids.shape == (200, task.length) and (ids[:, 0] == preflight.BOS).all() and (ids[:, -2] == preflight.QUERY).all()
    assert (targets[:, :-1] == -100).all() and int(ids.max()) < task.vocab
    if kind == "recall":                                   # decode the pair tokens
        offset = ids[:, 1:-2] - (3 + 10 + 5)
        assert (offset >= 0).all()
        keys, values = offset // 5 + 3, task.value_token(offset % 5)
    else:
        keys, values = ids[:, 1:-2:2], ids[:, 2:-2:2]
    assert ((keys >= 3) & (keys < 13)).all() and ((values >= 13) & (values < 18)).all()
    assert all(len(set(row.tolist())) == 6 for row in keys)                    # distinct keys
    for b in range(200):
        (pos,) = (keys[b] == ids[b, -1]).nonzero()[0]
        assert targets[b, -1] == values[b, pos]                                # the bound value


def test_every_variant_builds_and_the_budget_matches_a_real_run() -> None:
    assert abs(preflight.REAL_RUN_BETA_BUDGET - 1.74) < 1e-9
    for cfg, _ in preflight.VARIANTS.values():
        model = preflight.build_model(cfg, 40)
        assert any(n.endswith(preflight.SHARPNESS_NAMES) for n, _ in model.named_parameters())
