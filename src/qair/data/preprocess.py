"""Raw ProsQA JSON -> one cached, format-independent .pt file (CLAUDE.md section 5).

Usage:
    python -m qair.data.preprocess [CONFIG.yaml] [key.sub=value ...]
    (with no YAML file, `configs/data/prosqa.yaml` is used)

Steps: make sure the raw files are present and match their pinned SHA-256 (downloading if
needed), then load the cache if it exists or build it, then print the dataset statistics.

Cache file: `<processed>/<name>_<key>.pt`, with
    key = sha1({name, raw-file SHA-256s, PREPROCESS_VERSION})[:10].
Bump PREPROCESS_VERSION whenever this file or tokenizer.py changes what ends up in the
cache, so a stale cache can never be loaded.

The cache is a plain dict, loaded with `torch.load(weights_only=True)`:
    version, key, source {repo, commit}, raw_sha256 {split: hex}, vocab [str],
    splits {split: [record]}, stats {...}
Each record:
    idx          position in the raw split
    question     token ids of the question text (facts, then "Is X a A or B?")
    steps        one token-id list per gold reasoning step
    answer       token ids of "X is a T."
    concept_pos  index in `answer` of the concept token T
    options      [id_A, id_B]: the two candidate tokens in QUESTION order, never target-first,
                 so no code path can read the label off the candidate order
    label        0 or 1: which option is the gold answer
    graph        {idx_to_symbol, edges, root, target, neg_target}, copied from the raw record
                 (used by the Phase 6 frontier analysis)
    meta         {n_steps, n_nodes, n_edges}, for the per-difficulty breakdown
"""
from __future__ import annotations

import json
import os
import re
import statistics
from collections import Counter
from itertools import chain
from pathlib import Path
from typing import Iterator, NamedTuple

import torch

from qair.config import Config, cli_config
from qair.data.dataset import FORMATS, build_sequence
from qair.data.download import DEFAULT_CONFIG, SPLITS, download, raw_file
from qair.data.tokenizer import SPECIAL_TOKENS, WordTokenizer
from qair.paths import Paths, resolve_paths, stage_file
from qair.utils.hashing import sha1_json

PREPROCESS_VERSION = 1
QUESTION_RE = re.compile(r"Is (\w+) a (\w+) or (\w+)\?$")
ANSWER_RE = re.compile(r"^(\w+) is a (\w+)\.$")
GRAPH_KEYS = ("idx_to_symbol", "edges", "root", "target", "neg_target")


class Loaded(NamedTuple):
    """Result of `load_or_build`."""

    cache: dict
    path: Path
    built: bool  # True if the cache was built in this call, False if it was loaded


# --------------------------------------------------------------------------------------
# Per-record encoding
# --------------------------------------------------------------------------------------
def train_texts(train: list[dict]) -> Iterator[str]:
    """All text of the train split (questions, answers, steps): the vocabulary source."""
    for record in train:
        yield record["question"]
        yield record["answer"]
        yield from record["steps"]


def encode_record(raw: dict, idx: int, tok: WordTokenizer, where: str = "") -> dict:
    """Tokenise and validate one raw problem.

    Raises:
        ValueError: if the question, answer, options and graph do not agree with each other.
    """
    def fail(message: str) -> None:
        raise ValueError(f"{where}record {idx}: {message}")

    sym = raw["idx_to_symbol"]
    entity, target, neg = sym[raw["root"]], sym[raw["target"]], sym[raw["neg_target"]]
    question_match = QUESTION_RE.search(raw["question"])
    answer_match = ANSWER_RE.match(raw["answer"])
    if question_match is None:
        fail("question does not end with 'Is X a A or B?'")
    if answer_match is None:
        fail(f"answer is not of the form 'X is a T.': {raw['answer']!r}")
    q_entity, option_a, option_b = question_match.groups()
    if not q_entity == answer_match.group(1) == entity:
        fail(f"entity mismatch: question {q_entity!r}, answer {answer_match.group(1)!r}, root {entity!r}")
    if answer_match.group(2) != target:
        fail(f"answer concept {answer_match.group(2)!r} is not idx_to_symbol[target] = {target!r}")
    if option_a == option_b or {option_a, option_b} != {target, neg}:
        fail(f"options {option_a!r}/{option_b!r} are not {{target, neg_target}} = {{{target!r}, {neg!r}}}")

    options: list[int] = []
    for word in (option_a, option_b):
        ids = tok.encode(word)
        if len(ids) != 1 or ids[0] == tok.unk_id:
            fail(f"option {word!r} is not a single known token")
        options.append(ids[0])
    label = 0 if option_a == target else 1
    answer = tok.encode(raw["answer"])
    positions = [i for i, t in enumerate(answer) if t == options[label]]
    if len(positions) != 1:
        fail("the concept token must appear exactly once in the answer")

    return {
        "idx": idx,
        "question": tok.encode(raw["question"]),
        "steps": [tok.encode(step) for step in raw["steps"]],
        "answer": answer,
        "concept_pos": positions[0],
        "options": options,
        "label": label,
        "graph": {key: raw[key] for key in GRAPH_KEYS},
        "meta": {"n_steps": len(raw["steps"]), "n_nodes": len(sym), "n_edges": len(raw["edges"])},
    }


# --------------------------------------------------------------------------------------
# Whole-dataset build
# --------------------------------------------------------------------------------------
def compute_stats(raw: dict[str, list[dict]], splits: dict[str, list[dict]], tok: WordTokenizer) -> dict:
    """Counts, <unk> rates, answer-order bias, difficulty spread and cross-split duplicates."""
    questions = {split: {r["question"] for r in raw[split]} for split in SPLITS}
    stats: dict = {
        "vocab_size": len(tok),
        "duplicates": {
            "valid_in_train": len(questions["valid"] & questions["train"]),
            "test_in_train": len(questions["test"] & questions["train"]),
            "test_in_valid": len(questions["test"] & questions["valid"]),
        },
        "splits": {},
    }
    for split in SPLITS:
        records = splits[split]
        tokens = [t for r in records for t in chain(r["question"], r["answer"], *r["steps"])]
        nodes = [r["meta"]["n_nodes"] for r in records]
        edges = [r["meta"]["n_edges"] for r in records]
        stats["splits"][split] = {
            "count": len(records),
            "tokens": len(tokens),
            "unk_tokens": sum(t == tok.unk_id for t in tokens),
            "answer_is_first_option": sum(r["label"] == 0 for r in records) / len(records),
            "steps": dict(sorted(Counter(r["meta"]["n_steps"] for r in records).items())),
            "nodes_min_median_max": [min(nodes), statistics.median(nodes), max(nodes)],
            "edges_min_median_max": [min(edges), statistics.median(edges), max(edges)],
        }
    return stats


def check_counts(splits: dict[str, list], expected: dict[str, int]) -> None:
    """Raise if any split size differs from the one asserted in the data config."""
    actual = {split: len(splits[split]) for split in SPLITS}
    wrong = {s: (actual[s], n) for s, n in expected.items() if actual.get(s) != n}
    if wrong:
        detail = ", ".join(f"{s}: got {a}, expected {e}" for s, (a, e) in wrong.items())
        raise ValueError(f"split sizes differ from data.expected_counts ({detail})")


def build_cache(raw: dict[str, list[dict]], raw_sha256: dict[str, str], cfg: Config, key: str) -> dict:
    """Build the full cache dict from the raw splits (the vocabulary comes from train only)."""
    tok = WordTokenizer.build(train_texts(raw["train"]))
    splits = {
        split: [encode_record(r, i, tok, where=f"{split} ") for i, r in enumerate(raw[split])]
        for split in SPLITS
    }
    check_counts(splits, cfg.data.expected_counts)
    return {
        "version": PREPROCESS_VERSION,
        "key": key,
        "source": {"repo": cfg.data.source_repo, "commit": cfg.data.source_commit},
        "raw_sha256": dict(raw_sha256),
        "vocab": tok.itos,
        "splits": splits,
        "stats": compute_stats(raw, splits, tok),
    }


def cache_key(name: str, raw_sha256: dict[str, str]) -> str:
    """10-character content key: dataset name, raw-file hashes and PREPROCESS_VERSION."""
    return sha1_json({"name": name, "raw_sha256": raw_sha256, "version": PREPROCESS_VERSION})[:10]


def load_or_build(cfg: Config, paths: Paths | None = None) -> Loaded:
    """Return the processed cache for `cfg.data`, building and saving it if needed.

    The raw files are verified (and downloaded if missing) first. A new cache is written
    to a temp file and moved into place with `os.replace`. The cache is always read back
    from disk with `weights_only=True` (staged to the scratch dir if one is set), so the
    first run checks exactly what later runs will load.
    """
    paths = paths or resolve_paths(cfg.paths)
    raw_dir = paths.raw / cfg.data.name
    raw_sha256 = download(cfg.data, raw_dir)
    key = cache_key(cfg.data.name, raw_sha256)
    path = paths.processed / f"{cfg.data.name}_{key}.pt"
    built = not path.exists()
    if built:
        raw = {s: json.loads(raw_file(raw_dir, cfg.data.name, s).read_text(encoding="utf-8")) for s in SPLITS}
        cache = build_cache(raw, raw_sha256, cfg, key)
        tmp = path.with_name(path.name + ".tmp")
        try:
            torch.save(cache, tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    cache = torch.load(stage_file(path, paths), weights_only=True)
    if cache.get("key") != key or cache.get("version") != PREPROCESS_VERSION:
        raise ValueError(f"{path} does not match key {key} / version {PREPROCESS_VERSION}; delete it")
    check_counts(cache["splits"], cfg.data.expected_counts)
    return Loaded(cache=cache, path=path, built=built)


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def _percentile(values: list[int], q: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def format_report(cache: dict, max_len: int) -> str:
    """Readable summary of the cache: vocab, per-split stats, leakage checks, lengths."""
    tok = WordTokenizer(cache["vocab"])
    stats = cache["stats"]
    words = tok.itos[len(SPECIAL_TOKENS):]
    lines = [
        f"vocab: {len(tok)} = {len(SPECIAL_TOKENS)} special + {len(words)} words (train split only)",
        "  " + " ".join(words),
        "",
        f"{'split':6s} {'count':>6s} {'<unk>':>9s} {'gold=1st opt':>12s}  {'steps 3/4/5/6':<22s} "
        f"{'nodes min/med/max':<18s} edges min/med/max",
    ]
    for split in SPLITS:
        s = stats["splits"][split]
        steps = "/".join(str(s["steps"].get(k, 0)) for k in (3, 4, 5, 6))
        nodes = "/".join(f"{v:g}" for v in s["nodes_min_median_max"])
        edges = "/".join(f"{v:g}" for v in s["edges_min_median_max"])
        lines.append(f"{split:6s} {s['count']:>6d} {s['unk_tokens']:>4d}/{s['tokens'] // 1000:>3d}k "
                     f"{s['answer_is_first_option']:>12.1%}  {steps:<22s} {nodes:<18s} {edges}")
    dup = stats["duplicates"]
    lines += ["", "leakage check, questions shared across splits: "
              + ", ".join(f"{k} = {v}" for k, v in dup.items()), "",
              f"input length (tokens, incl. specials) vs model.max_len = {max_len}:"]
    for fmt in FORMATS:
        parts = []
        for split in SPLITS:
            lengths = [len(build_sequence(r, fmt, tok).seq) - 1 for r in cache["splits"][split]]
            parts.append(f"{split} p50 {_percentile(lengths, .5)} / p95 {_percentile(lengths, .95)} "
                         f"/ max {max(lengths)}")
        lines.append(f"  {fmt:6s}: " + " | ".join(parts))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Verify the raw files, load or build the processed cache, and print its statistics."""
    cfg = cli_config(argv, description=main.__doc__, default_file=DEFAULT_CONFIG)
    result = load_or_build(cfg)
    print(f"{'built' if result.built else 'loaded'} {result.path}")
    print(f"key {result.cache['key']}  preprocess v{result.cache['version']}  "
          f"source {result.cache['source']['repo']}@{result.cache['source']['commit'][:7]}\n")
    print(format_report(result.cache, cfg.model.max_len))


if __name__ == "__main__":
    main()
