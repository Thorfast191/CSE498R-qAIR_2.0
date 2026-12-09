"""Tests for the Dataset layout (both formats), label masking and collate."""
from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader

from conftest import TRAIN
from qair.config import Config
from qair.data.dataset import IGNORE_INDEX, ProsQADataset, collate, make_collate
from qair.data.preprocess import load_or_build
from qair.data.tokenizer import WordTokenizer


@pytest.fixture
def cache(fake_cfg: Config) -> dict:
    return load_or_build(fake_cfg).cache


def full_sequence(item: dict) -> torch.Tensor:
    """Undo the shift: seq = input_ids + the last label."""
    return torch.cat([item["input_ids"], item["labels"][-1:]])


def test_no_cot_layout(cache: dict) -> None:
    ds = ProsQADataset.from_cache(cache, "train", "no_cot", max_len=512)
    for raw, i in zip(TRAIN, range(len(ds))):
        text = ds.tokenizer.decode(full_sequence(ds[i]))
        assert text == f"<bos> {raw['question']} <ans> {raw['answer']} <eos>"


def test_cot_layout(cache: dict) -> None:
    ds = ProsQADataset.from_cache(cache, "train", "cot", max_len=512)
    for raw, i in zip(TRAIN, range(len(ds))):
        text = ds.tokenizer.decode(full_sequence(ds[i]))
        steps = " ".join(raw["steps"])
        assert text == f"<bos> {raw['question']} <cot> {steps} </cot> <ans> {raw['answer']} <eos>"


@pytest.mark.parametrize("fmt, first_target", [("no_cot", "<ans>"), ("cot", "<cot>")])
def test_loss_only_after_the_question(cache: dict, fmt: str, first_target: str) -> None:
    ds = ProsQADataset.from_cache(cache, "train", fmt, max_len=512)
    for i in range(len(ds)):
        item = ds[i]
        p = item["prompt_len"]
        labels, seq = item["labels"], full_sequence(item)
        assert (labels[: p - 1] == IGNORE_INDEX).all()      # targets inside <bos> question
        assert (labels[p - 1:] != IGNORE_INDEX).all()       # everything after is supervised
        assert torch.equal(labels[p - 1:], seq[p:])         # correctly shifted by one
        assert ds.tokenizer.itos[int(labels[p - 1])] == first_target
        assert ds.tokenizer.itos[int(labels[-1])] == "<eos>"


@pytest.mark.parametrize("fmt", ["no_cot", "cot"])
def test_concept_index_points_at_the_gold_option(cache: dict, fmt: str) -> None:
    ds = ProsQADataset.from_cache(cache, "train", fmt, max_len=512)
    for i in range(len(ds)):
        item = ds[i]
        c = item["concept_index"]
        assert int(item["labels"][c]) == int(item["options"][item["label"]])
        assert ds.tokenizer.itos[int(item["input_ids"][c])] == "a"  # "... is a <concept>"


def test_formats_share_the_same_prompt(cache: dict) -> None:
    a = ProsQADataset.from_cache(cache, "valid", "no_cot", max_len=512)[0]
    b = ProsQADataset.from_cache(cache, "valid", "cot", max_len=512)[0]
    p = a["prompt_len"]
    assert p == b["prompt_len"] and torch.equal(a["input_ids"][:p], b["input_ids"][:p])


def test_collate_right_pads(cache: dict) -> None:
    ds = ProsQADataset.from_cache(cache, "train", "cot", max_len=512)
    tok = WordTokenizer(cache["vocab"])
    items = [ds[0], ds[1]]
    batch = collate(items, pad_id=tok.pad_id)
    lengths = [len(it["input_ids"]) for it in items]
    width = max(lengths)
    assert batch["input_ids"].shape == batch["labels"].shape == (2, width)
    assert batch["lengths"].tolist() == lengths
    for row, (item, n) in enumerate(zip(items, lengths)):
        assert torch.equal(batch["input_ids"][row, :n], item["input_ids"])
        assert (batch["input_ids"][row, n:] == tok.pad_id).all()
        assert (batch["labels"][row, n:] == IGNORE_INDEX).all()
    assert batch["options"].shape == (2, 2)
    assert batch["label"].tolist() == [items[0]["label"], items[1]["label"]]


def test_dataloader_with_picklable_collate(cache: dict) -> None:
    ds = ProsQADataset.from_cache(cache, "train", "no_cot", max_len=512)
    batches = list(DataLoader(ds, batch_size=3, collate_fn=make_collate(ds.tokenizer)))
    assert [b["input_ids"].shape[0] for b in batches] == [3, 1]


def test_too_long_sequences_raise(cache: dict) -> None:
    with pytest.raises(ValueError, match="exceed max_len"):
        ProsQADataset.from_cache(cache, "train", "cot", max_len=20)


def test_unknown_format_raises(cache: dict) -> None:
    with pytest.raises(ValueError, match="unknown format"):
        ProsQADataset.from_cache(cache, "train", "chain", max_len=512)


# --------------------------------------------------------------------------------------
# Stratified training subsets (data.train_subset)
# --------------------------------------------------------------------------------------
def synthetic_records(counts: dict[int, int]) -> list[dict]:
    """Records with only the fields the subset needs: idx and meta.n_steps."""
    steps = [s for s, n in sorted(counts.items()) for _ in range(n)]
    return [{"idx": i, "meta": {"n_steps": s}} for i, s in enumerate(steps)]


def test_stratified_subset_is_proportional_exact_and_fixed() -> None:
    from collections import Counter

    from qair.data.dataset import stratified_subset

    records = synthetic_records({3: 500, 4: 300, 5: 150, 6: 50})
    subset = stratified_subset(records, 100)
    assert len(subset) == 100
    assert Counter(r["meta"]["n_steps"] for r in subset) == {3: 50, 4: 30, 5: 15, 6: 5}
    assert [r["idx"] for r in subset] == sorted(r["idx"] for r in subset)
    assert subset == stratified_subset(records, 100)            # same subset for every run/seed
    assert len(stratified_subset(records, 7)) == 7              # rounding still hits the total
    assert stratified_subset(records, "full") == records


@pytest.mark.parametrize("bad", [0, 1001, "half"])
def test_stratified_subset_rejects_bad_sizes(bad) -> None:
    from qair.data.dataset import stratified_subset

    with pytest.raises(ValueError):
        stratified_subset(synthetic_records({3: 600, 4: 400}), bad)


# --------------------------------------------------------------------------------------
# Hop filters (data.train_hops / data.eval_hops)
# --------------------------------------------------------------------------------------
def test_filter_and_split_by_hops() -> None:
    from qair.data.dataset import filter_hops, hops_label, split_by_hops

    records = synthetic_records({3: 4, 4: 3, 5: 2, 6: 1})
    hops = lambda rs: sorted({r["meta"]["n_steps"] for r in rs})  # noqa: E731
    assert filter_hops(records, None) == records
    assert hops(filter_hops(records, {3, 4})) == [3, 4] and len(filter_hops(records, {3, 4})) == 7
    # trained on 3-4, everything evaluated: in-distribution 3-4, held out 5-6
    in_dist, held_out = split_by_hops(records, {3, 4}, None)
    assert (hops(in_dist), hops(held_out), len(in_dist), len(held_out)) == ([3, 4], [5, 6], 7, 3)
    # eval_hops narrows what is evaluated at all
    in_dist, held_out = split_by_hops(records, {3, 4}, {4, 5})
    assert (hops(in_dist), hops(held_out)) == ([4], [5])
    # trained on every hop: nothing is held out
    assert split_by_hops(records, None, None) == (records, [])
    assert split_by_hops(records, None, {6}) == (filter_hops(records, {6}), [])
    assert [hops_label(rs) for rs in (records, in_dist, filter_hops(records, {3, 5}), [])] == \
        ["3-6", "4", "3,5", "none"]
