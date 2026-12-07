"""Tests for the processed cache: build/load, keying, validation, stats (fake data only)."""
from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest
import torch

from conftest import FAKE_SPLITS, make_problem, write_splits
from qair.config import Config
from qair.data import preprocess
from qair.data.preprocess import QUESTION_RE, load_or_build
from qair.data.tokenizer import WordTokenizer


def test_build_then_load_gives_identical_cache(fake_cfg: Config) -> None:
    first = load_or_build(fake_cfg)
    assert first.built and re.fullmatch(r"prosqa_[0-9a-f]{10}\.pt", first.path.name)
    assert not list(first.path.parent.glob("*.tmp"))
    second = load_or_build(fake_cfg)
    assert not second.built and second.path == first.path
    assert second.cache == first.cache


def test_cache_loads_with_weights_only(fake_cfg: Config) -> None:
    path = load_or_build(fake_cfg).path
    assert torch.load(path, weights_only=True)["version"] == preprocess.PREPROCESS_VERSION


def test_vocab_comes_from_train_only(fake_cfg: Config) -> None:
    cache = load_or_build(fake_cfg).cache
    tok = WordTokenizer(cache["vocab"])
    assert "zogpus" not in tok.stoi
    assert tok.unk_id in cache["splits"]["valid"][0]["question"]
    stats = cache["stats"]["splits"]
    assert (stats["train"]["unk_tokens"], stats["valid"]["unk_tokens"], stats["test"]["unk_tokens"]) == (0, 1, 0)


def test_records_keep_question_order_label_and_concept(fake_cfg: Config) -> None:
    cache = load_or_build(fake_cfg).cache
    tok = WordTokenizer(cache["vocab"])
    for split, raws in FAKE_SPLITS.items():
        for raw, rec in zip(raws, cache["splits"][split]):
            first, second = QUESTION_RE.search(raw["question"]).groups()[1:]
            assert [tok.itos[i] for i in rec["options"]] == [first, second]  # question order
            target_word = raw["idx_to_symbol"][raw["target"]]
            assert tok.itos[rec["options"][rec["label"]]] == target_word
            assert rec["answer"][rec["concept_pos"]] == rec["options"][rec["label"]]
            assert rec["graph"] == {k: raw[k] for k in preprocess.GRAPH_KEYS}
            assert rec["meta"] == {"n_steps": len(raw["steps"]), "n_nodes": len(raw["idx_to_symbol"]),
                                   "n_edges": len(raw["edges"])}
            if tok.unk_id not in rec["question"]:  # valid[0] holds an unseen word
                assert tok.decode(rec["question"]) == raw["question"]
    assert [r["label"] for r in cache["splits"]["train"]] == [0, 1, 0, 1]


def test_stats_report_order_bias_and_duplicates(fake_cfg: Config) -> None:
    stats = load_or_build(fake_cfg).cache["stats"]
    assert stats["splits"]["train"]["answer_is_first_option"] == 0.5
    assert stats["duplicates"] == {"valid_in_train": 0, "test_in_train": 1, "test_in_valid": 0}
    assert stats["splits"]["train"]["steps"] == {2: 2, 3: 1, 4: 1}  # path lengths 3, 2, 4, 2


def test_key_changes_with_raw_bytes_and_version(
    fake_cfg: Config, fake_remote: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = load_or_build(fake_cfg).path

    changed = copy.deepcopy(FAKE_SPLITS)
    changed["train"][0]["question"] = "Every wumpus is a lempus. " + changed["train"][0]["question"]
    write_splits(fake_remote, changed)
    fake_cfg.data.source_commit = "test2"  # new commit -> re-download -> new raw hashes
    new_raw = load_or_build(fake_cfg).path
    assert new_raw != original

    monkeypatch.setattr(preprocess, "PREPROCESS_VERSION", preprocess.PREPROCESS_VERSION + 1)
    new_version = load_or_build(fake_cfg).path
    assert new_version not in (original, new_raw)


def test_count_mismatch_raises_and_writes_nothing(fake_cfg: Config) -> None:
    fake_cfg.data.expected_counts["train"] = 99
    with pytest.raises(ValueError, match="train: got 4, expected 99"):
        load_or_build(fake_cfg)
    assert not list((Path(fake_cfg.paths.root) / "processed").glob("*"))


@pytest.mark.parametrize("corrupt, message", [
    (lambda r: r.update(answer=r["answer"].replace("zumpus", "jompus")), "answer concept"),
    (lambda r: r.update(question=r["question"].replace(" or jompus?", " or rempus?")), "options"),
    (lambda r: r.update(question=r["question"].replace("Is Tom", "Is Sally")), "entity mismatch"),
    (lambda r: r.update(question=r["question"][:-1]), "Is X a A or B"),
])
def test_inconsistent_records_are_rejected(fake_cfg: Config, fake_remote: Path, corrupt, message: str) -> None:
    broken = copy.deepcopy(FAKE_SPLITS)
    corrupt(broken["train"][0])
    write_splits(fake_remote, broken)
    with pytest.raises(ValueError, match=message):
        load_or_build(fake_cfg)


def test_option_must_be_a_known_token(fake_cfg: Config, fake_remote: Path) -> None:
    """An answer option unseen in train would make the two-way collapse meaningless."""
    splits = copy.deepcopy(FAKE_SPLITS)
    splits["valid"][1] = make_problem("Sally", "Alex", ["yumpus", "quopus"], "rempus", target_first=True)
    write_splits(fake_remote, splits)
    with pytest.raises(ValueError, match="not a single known token"):
        load_or_build(fake_cfg)
