"""Tests for checkpoint files, RNG capture and the resume-safe CSV logs."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from qair.utils.ckpt import (capture_rng, env_info, git_info, load_checkpoint, load_latest,
                             restore_rng, save_checkpoint)
from qair.utils.logging import CsvLogger, append_jsonl, epoch_timing, read_csv


def draw() -> tuple:
    return random.random(), float(np.random.rand()), torch.rand(3).tolist()


def test_rng_roundtrip_survives_a_weights_only_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(1); random.seed(1); np.random.seed(1)
    save_checkpoint({"rng": capture_rng()}, tmp_path / "last.pt")
    expected = draw()
    draw()  # move every generator on
    restore_rng(load_checkpoint(tmp_path / "last.pt")["rng"])
    assert draw() == expected


def test_save_is_atomic_and_rotates_previous(tmp_path: Path) -> None:
    save_checkpoint({"step": 1}, tmp_path / "last.pt", keep_previous=True)
    save_checkpoint({"step": 2}, tmp_path / "last.pt", keep_previous=True)
    assert load_checkpoint(tmp_path / "last.pt")["step"] == 2
    assert load_checkpoint(tmp_path / "prev.pt")["step"] == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_load_latest_falls_back_to_prev_when_last_is_corrupt(tmp_path: Path) -> None:
    assert load_latest(tmp_path) is None
    save_checkpoint({"step": 1}, tmp_path / "last.pt", keep_previous=True)
    save_checkpoint({"step": 2}, tmp_path / "last.pt", keep_previous=True)
    (tmp_path / "last.pt").write_bytes(b"truncated by a dying session")
    with pytest.warns(UserWarning, match="previous checkpoint"):
        assert load_latest(tmp_path)["step"] == 1


def test_provenance_fields() -> None:
    assert set(git_info()) == {"commit", "dirty"}
    assert {"python", "torch", "numpy", "cuda", "gpu"} <= set(env_info())


def test_csv_logger_drops_rows_after_the_resume_step(tmp_path: Path) -> None:
    path = tmp_path / "log.csv"
    log = CsvLogger(path, ["step", "loss"])
    for step in range(1, 6):
        log.log(step=step, loss=0.1 * step)
    CsvLogger(path, ["step", "loss"], resume_from=3).log(step=4, loss=9.0)
    rows = read_csv(path)
    assert [r["step"] for r in rows] == ["1", "2", "3", "4"] and rows[-1]["loss"] == "9.0"
    assert float(rows[0]["loss"]) == 0.1                        # repr round-trips exactly
    CsvLogger(path, ["step", "loss"])                           # a fresh run starts empty
    assert read_csv(path) == []


def test_append_jsonl_and_epoch_timing(tmp_path: Path) -> None:
    append_jsonl(tmp_path / "runs.jsonl", {"a": 1})
    append_jsonl(tmp_path / "runs.jsonl", {"a": 2})
    lines = (tmp_path / "runs.jsonl").read_text().splitlines()
    assert [json.loads(line)["a"] for line in lines] == [1, 2]

    fields = ["epoch", "step", "train_s", "eval_s", "tokens_per_s", "resumed"]
    log = CsvLogger(tmp_path / "epoch_log.csv", fields)
    log.log(epoch=1, step=5, train_s=10.0, eval_s=1.0, tokens_per_s=100.0, resumed=False)
    log.log(epoch=2, step=10, train_s=2.0, eval_s=1.0, tokens_per_s=50.0, resumed=True)  # partial
    log.log(epoch=3, step=15, train_s=12.0, eval_s=1.0, tokens_per_s=120.0, resumed=False)
    timing = epoch_timing(tmp_path / "epoch_log.csv")
    assert timing["epochs_measured"] == 2 and timing["epoch_s"] == 12.0
