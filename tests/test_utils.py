"""Tests for hashing, seeding and real-DOF parameter counting."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from qair.utils.hashing import sha1_json, sha256_file
from qair.utils.params import count_real_params, relative_gap
from qair.utils.seed import set_seed


def test_sha256_file_known_vector(tmp_path: Path) -> None:
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_sha1_json_ignores_key_order() -> None:
    assert sha1_json({"a": 1, "b": {"c": 2, "d": 3}}) == sha1_json({"b": {"d": 3, "c": 2}, "a": 1})
    assert sha1_json({"a": 1}) != sha1_json({"a": 2})


def test_sha1_json_rejects_non_json_values() -> None:
    with pytest.raises(TypeError):
        sha1_json({"path": Path("/tmp")})


def test_set_seed_makes_all_generators_reproducible() -> None:
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        set_seed(123)
        first = (random.random(), np.random.rand(), torch.rand(3))
        set_seed(123)
        second = (random.random(), np.random.rand(), torch.rand(3))
    finally:
        torch.use_deterministic_algorithms(was_deterministic)
    assert first[0] == second[0] and first[1] == second[1]
    assert torch.equal(first[2], second[2])


def test_complex_parameters_count_twice() -> None:
    module = nn.Module()
    module.w = nn.Parameter(torch.zeros(3, 4, dtype=torch.cfloat))
    module.b = nn.Parameter(torch.zeros(5))
    assert count_real_params(module) == 2 * 12 + 5


def test_trainable_only_skips_frozen_parameters() -> None:
    layer = nn.Linear(4, 3)  # 12 weights + 3 biases
    layer.bias.requires_grad_(False)
    assert count_real_params(layer) == 15
    assert count_real_params(layer, trainable_only=True) == 12


def test_relative_gap() -> None:
    assert relative_gap(101, 100) == pytest.approx(0.01)
    assert relative_gap(99, 100) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        relative_gap(1, 0)
