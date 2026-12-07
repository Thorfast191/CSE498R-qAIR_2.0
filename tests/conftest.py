"""Shared fixtures: a tiny fake ProsQA dataset in the real schema (no network needed)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pytest

from qair.config import Config, DataConfig, PathsConfig


def make_problem(
    entity: str,
    other: str,
    path: Sequence[str],
    neg: str,
    target_first: bool,
    extra_facts: Sequence[str] = (),
) -> dict:
    """A small valid ProsQA-style problem.

    `entity` reaches the target `path[-1]` through `path`; the wrong option `neg` is
    reachable only from the distractor entity `other`. `target_first` sets the option
    order in the question.
    """
    symbols = [other, entity, *path, neg]
    index = {s: i for i, s in enumerate(symbols)}
    hops = [entity, *path]
    steps = [f"{entity} is a {path[0]}."] + [f"Every {a} is a {b}." for a, b in zip(path, path[1:])]
    facts = [*reversed(steps), f"{other} is a {neg}.", *extra_facts]
    first, second = (path[-1], neg) if target_first else (neg, path[-1])
    return {
        "question": " ".join(facts) + f" Is {entity} a {first} or {second}?",
        "answer": f"{entity} is a {path[-1]}.",
        "steps": steps,
        "idx_to_symbol": symbols,
        "edges": [[index[a], index[b]] for a, b in zip(hops, hops[1:])] + [[index[other], index[neg]]],
        "root": 1,
        "target": index[path[-1]],
        "neg_target": index[neg],
    }


TRAIN = [
    make_problem("Tom", "Sally", ["wumpus", "yumpus", "zumpus"], "jompus", target_first=True),
    make_problem("Sally", "Tom", ["jompus", "lempus"], "rempus", target_first=False),
    make_problem("Alex", "Bob", ["rempus", "wumpus", "lempus", "zumpus"], "yumpus", target_first=True),
    make_problem("Bob", "Alex", ["zumpus", "jompus"], "wumpus", target_first=False),
]
VALID = [
    # "zogpus" never occurs in train, so it must become <unk>.
    make_problem("Tom", "Bob", ["lempus", "rempus"], "zumpus", target_first=True,
                 extra_facts=["Every lempus is a zogpus."]),
    make_problem("Sally", "Alex", ["yumpus", "jompus", "wumpus"], "rempus", target_first=False),
]
TEST = [
    make_problem("Alex", "Tom", ["wumpus", "rempus"], "jompus", target_first=False),
    TRAIN[0],  # a deliberate train/test duplicate, which the leakage check must report
]
FAKE_SPLITS = {"train": TRAIN, "valid": VALID, "test": TEST}


def write_splits(directory: Path, splits: dict[str, list[dict]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for split, records in splits.items():
        (directory / f"prosqa_{split}.json").write_text(json.dumps(records), encoding="utf-8")


@pytest.fixture
def fake_remote(tmp_path: Path) -> Path:
    """A folder playing the role of the GitHub source, holding the fake raw splits."""
    remote = tmp_path / "remote"
    write_splits(remote, FAKE_SPLITS)
    return remote


@pytest.fixture
def fake_cfg(fake_remote: Path, tmp_path: Path) -> Config:
    """A config that downloads the fake splits via file:// into a temporary root."""
    cfg = Config()
    cfg.paths = PathsConfig(root=str(tmp_path / "root"))
    cfg.data = DataConfig(
        name="prosqa",
        source_repo="local/test",
        source_commit="test",
        url_template=fake_remote.as_uri() + "/prosqa_{split}.json",
        expected_counts={split: len(records) for split, records in FAKE_SPLITS.items()},
    )
    return cfg
