"""Checks on the real ProsQA files. Skipped when they have not been downloaded.

The cache is built in memory from the raw files, so this never writes into the workspace.
"""
from __future__ import annotations

import json

import pytest

from qair.config import PathsConfig, load_config
from qair.data.dataset import FORMATS, ProsQADataset, filter_hops, split_by_hops
from qair.data.symbolic import parse_symbolic
from qair.data.download import DEFAULT_CONFIG, SPLITS, raw_file
from qair.data.preprocess import build_cache, cache_key
from qair.eval import fewer_parents_rule
from qair.paths import resolve_paths
from qair.utils.hashing import sha256_file

pytestmark = pytest.mark.real_data
CFG = load_config(DEFAULT_CONFIG)
RAW_DIR = resolve_paths(PathsConfig(), create=False).raw / CFG.data.name
FILES = {split: raw_file(RAW_DIR, CFG.data.name, split) for split in SPLITS}

if not all(path.exists() for path in FILES.values()):
    pytest.skip("real ProsQA files not downloaded (python -m qair.data.download)", allow_module_level=True)


@pytest.fixture(scope="module")
def cache() -> dict:
    hashes = {split: sha256_file(path) for split, path in FILES.items()}
    raw = {split: json.loads(path.read_text(encoding="utf-8")) for split, path in FILES.items()}
    return build_cache(raw, hashes, CFG, cache_key(CFG.data.name, hashes))


def test_files_match_pinned_hashes(cache: dict) -> None:
    assert cache["raw_sha256"] == CFG.data.sha256


def test_split_counts(cache: dict) -> None:
    assert {s: len(cache["splits"][s]) for s in SPLITS} == {"train": 17886, "valid": 300, "test": 500}


def test_no_leakage_and_no_order_shortcut(cache: dict) -> None:
    stats = cache["stats"]
    assert set(stats["duplicates"].values()) == {0}
    for split in SPLITS:
        assert 0.45 <= stats["splits"][split]["answer_is_first_option"] <= 0.55
        assert stats["splits"][split]["unk_tokens"] == 0


@pytest.mark.parametrize("data_format", ["text", "symbolic"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_every_sequence_fits_default_max_len(cache: dict, fmt: str, data_format: str) -> None:
    for split in SPLITS:
        ProsQADataset.from_cache(cache, split, fmt, CFG.model.max_len, data_format)  # raises if too long


@pytest.mark.parametrize("relabel, epoch", [(False, None), (False, 7), (True, 7)])
def test_symbolic_round_trip_on_every_real_problem(cache: dict, relabel: bool, epoch: int | None) -> None:
    """Every real problem converts and parses back to its own graph, candidates and answer,
    and its chain of thought is a real shortest path with len(steps) hops (fixed layout, a
    re-drawn training layout, and a relabelled one)."""
    for split in SPLITS:
        ds = ProsQADataset.from_cache(cache, split, "cot", CFG.model.max_len, "symbolic", relabel=relabel,
                                      reshuffle=epoch is not None)
        if epoch is not None:
            ds.set_epoch(0, epoch)
        node_tok = ds.tokenizer.itos
        for r, enc in zip(ds.records, ds.encoded):
            parsed = parse_symbolic([node_tok[i] for i in enc.seq])
            g = r["graph"]
            assert parsed["n_edges"] == len(g["edges"]) == len(parsed["edges"])        # no edge lost
            nodes = lambda edges: {x for e in edges for x in e}  # noqa: E731
            assert len(nodes(parsed["edges"])) == len(nodes(g["edges"]))             # ids are 1-to-1
            assert [int(node_tok[t]) for t in enc.options] == parsed["candidates"]
            assert parsed["candidates"][enc.label] == parsed["answer"]
            path = [parsed["root"], *parsed["path"]]
            assert len(parsed["path"]) == len(r["steps"]) and parsed["path"][-1] == parsed["answer"]
            assert all(e in parsed["edges"] for e in zip(path, path[1:]))
            if not relabel:
                assert parsed["edges"] == {tuple(e) for e in g["edges"]} and parsed["root"] == g["root"]
                assert parsed["answer"] == g["target"]
            if epoch is None:
                assert enc.label == r["label"]                           # question order


def test_fewer_parents_rule_floor(cache: dict) -> None:
    """The "fewer parents" shortcut (no reasoning needed) on the evaluation blocks of the
    Zhu recipe (3-4 training hops): (rule accuracy, problems where the rule is wrong).
    Few problems defeat the rule, so `acc_rule_wrong` has a small n (none in valid 5-6)."""
    hops = {3, 4}
    floors = {}
    for split in ("valid", "test"):
        for name, block in zip((split, f"{split}_ood"), split_by_hops(cache["splits"][split], hops, None)):
            rule = [fewer_parents_rule(r["graph"]) for r in block]
            floors[name] = (round(sum(rule) / len(rule), 4), rule.count(0.0))
    assert floors == {"valid": (0.6459, 51), "valid_ood": (0.7907, 0),
                      "test": (0.6516, 82), "test_ood": (0.7160, 7)}


def test_three_to_four_hop_subset_matches_zhu_et_al(cache: dict) -> None:
    """Zhu et al. (2025), App. C, Table 4: 14,785 / 257 / 419 problems with 3-4 hops. Our
    train_hops=3-4 filter gives exactly these counts; the rest (5-6 hops) is held out."""
    hops = {3, 4}
    assert len(filter_hops(cache["splits"]["train"], hops)) == 14785
    blocks = {split: split_by_hops(cache["splits"][split], hops, None) for split in ("valid", "test")}
    assert {s: (len(a), len(b)) for s, (a, b) in blocks.items()} == {"valid": (257, 43), "test": (419, 81)}
