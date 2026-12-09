"""Checks on the real ProsQA files. Skipped when they have not been downloaded.

The cache is built in memory from the raw files, so this never writes into the workspace.
"""
from __future__ import annotations

import json

import pytest

from qair.config import PathsConfig, load_config
from qair.data.dataset import FORMATS, ProsQADataset, filter_hops, split_by_hops
from qair.data.download import DEFAULT_CONFIG, SPLITS, raw_file
from qair.data.preprocess import build_cache, cache_key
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


@pytest.mark.parametrize("fmt", FORMATS)
def test_every_sequence_fits_default_max_len(cache: dict, fmt: str) -> None:
    for split in SPLITS:
        ProsQADataset.from_cache(cache, split, fmt, max_len=CFG.model.max_len)  # raises if too long


def test_three_to_four_hop_subset_matches_zhu_et_al(cache: dict) -> None:
    """Zhu et al. (2025), App. C, Table 4: 14,785 / 257 / 419 problems with 3-4 hops. Our
    train_hops=3-4 filter gives exactly these counts; the rest (5-6 hops) is held out."""
    hops = {3, 4}
    assert len(filter_hops(cache["splits"]["train"], hops)) == 14785
    blocks = {split: split_by_hops(cache["splits"][split], hops, None) for split in ("valid", "test")}
    assert {s: (len(a), len(b)) for s, (a, b) in blocks.items()} == {"valid": (257, 43), "test": (419, 81)}
