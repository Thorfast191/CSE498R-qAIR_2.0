"""Tests for the symbolic input encoding (Zhu et al. 2025 layout), its training settings
(per-epoch re-layout, tied head, tanh GELU, decay on all parameters, no clipping) and the
rule-based reference metrics. CPU only, fake data (the real-data checks are in
test_real_data.py)."""
from __future__ import annotations

import copy
import random
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch import nn

from qair.config import Config, ConfigError, config_hash, load_config, validate
from qair.data.dataset import IGNORE_INDEX, ProsQADataset, build_sequence, tokenizer_for
from qair.data.preprocess import load_or_build
from qair.data.symbolic import (MAX_NODES, encode_symbolic, layout_rng, parse_symbolic, sample_path,
                                shortest_path_layers, symbolic_tokenizer, symbolic_vocab)
from qair.eval import evaluate, fewer_parents_rule, parent_counts
from qair.models.registry import build_model
from qair.paths import resolve_paths
from qair.train import Trainer, param_groups, train
from qair.utils.ckpt import load_checkpoint
from qair.utils.logging import read_csv
from qair.utils.params import count_real_params

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = REPO_ROOT / "configs" / "experiments"
FMTS = ("no_cot", "cot")


@pytest.fixture
def cache(fake_cfg: Config) -> dict:
    return load_or_build(fake_cfg).cache


def all_records(cache: dict) -> list[dict]:
    return [r for split in ("train", "valid", "test") for r in cache["splits"][split]]


def tokens(tok, ids) -> list[str]:
    return [tok.itos[i] for i in ids]


# ---- vocabulary and graph helpers ------------------------------------------------------
def test_symbolic_vocab_is_fixed_and_small() -> None:
    vocab = symbolic_vocab()
    assert vocab[0] == "<pad>" and len(vocab) == len(set(vocab)) == 8 + MAX_NODES + 3 == 42
    tok = symbolic_tokenizer()
    assert tok.pad_id == 0 and tok.itos[tok.ans_id] == "<ans>" and tok.itos[tok.cot_id] == "<cot>"


def test_shortest_path_layers_and_paths() -> None:
    # 0 -> {1, 2} -> 3 -> 4 (two shortest paths), plus a longer detour 0 -> 5 -> 6 -> 7 -> 4
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 4), (2, 8)]
    layers = shortest_path_layers(edges, root=0, target=4)
    assert layers == [[0], [1, 2], [3], [4]]
    seen = {tuple(sample_path(edges, layers, random.Random(i))) for i in range(50)}
    assert seen == {(1, 3, 4), (2, 3, 4)}            # both shortest paths, nothing else
    with pytest.raises(ValueError, match="not reachable"):
        shortest_path_layers(edges, root=4, target=0)


def test_fewer_parents_rule() -> None:
    g = {"edges": [[0, 2], [1, 2], [0, 3]], "target": 3, "neg_target": 2}
    assert parent_counts(g) == (1, 2) and fewer_parents_rule(g) == 1.0
    assert fewer_parents_rule({**g, "target": 2, "neg_target": 3}) == 0.0
    assert fewer_parents_rule({"edges": [[0, 2], [1, 3]], "target": 2, "neg_target": 3}) == 0.5


# ---- the converter -----------------------------------------------------------------------
@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("relabel", [False, True])
@pytest.mark.parametrize("epoch", [None, 0, 5])
def test_converter_round_trip(cache: dict, fmt: str, relabel: bool, epoch: int | None) -> None:
    """Parsing the tokens back gives the record's graph: every edge exactly once, the root,
    both candidates (in question order unless re-laid out), the answer, and a shortest path."""
    tok = symbolic_tokenizer()
    for r in all_records(cache):
        g = r["graph"]
        layers = shortest_path_layers(g["edges"], g["root"], g["target"])
        ex = encode_symbolic(r, fmt, tok, layers, layout_rng(r["idx"], 3, epoch),
                             shuffle_candidates=epoch is not None, relabel=relabel)
        parsed = parse_symbolic(tokens(tok, ex.seq))
        node = {i: ex.node_ids[i] for i in range(len(g["idx_to_symbol"]))}
        assert len(set(node.values())) == len(node) and all(0 <= v < MAX_NODES for v in node.values())
        if not relabel:
            assert node == {i: i for i in node}
        assert parsed["edges"] == {(node[u], node[v]) for u, v in g["edges"]}
        assert parsed["n_edges"] == len(g["edges"])
        assert parsed["root"] == node[g["root"]] and parsed["answer"] == node[g["target"]]
        assert sorted(parsed["candidates"]) == sorted([node[g["target"]], node[g["neg_target"]]])
        assert parsed["candidates"][ex.label] == node[g["target"]]
        assert tokens(tok, ex.options) == [str(c) for c in parsed["candidates"]]
        if epoch is None:                                # fixed layout: question order
            assert ex.label == r["label"]
        assert ex.seq[ex.concept_pos] == ex.options[ex.label] and ex.answer == [ex.seq[ex.concept_pos]]
        if fmt == "cot":
            path = [node[g["root"]], *parsed["path"]]
            assert len(parsed["path"]) == len(r["steps"])          # a shortest path: hops = steps
            assert all((u, v) in parsed["edges"] for u, v in zip(path, path[1:]))
            assert parsed["path"][-1] == node[g["target"]]
        else:
            assert parsed["path"] == []


def test_layout_matches_the_documented_example() -> None:
    record = {"idx": 0, "label": 1,
              "graph": {"idx_to_symbol": ["a", "b", "c", "d"], "edges": [[1, 2], [2, 3], [1, 0]],
                        "root": 1, "target": 3, "neg_target": 0}}
    tok = symbolic_tokenizer()
    layers = shortest_path_layers(record["graph"]["edges"], 1, 3)

    class NoShuffle(random.Random):
        def shuffle(self, x):  # keep the edge order of the record
            pass
    ex = encode_symbolic(record, "cot", tok, layers, NoShuffle(0), shuffle_candidates=False, relabel=False)
    assert " ".join(tokens(tok, ex.seq)) == ("<bos> 1 2 | 2 3 | 1 0 [Q] 0 3 [R] 1 "
                                             "<cot> 2 3 </cot> <ans> 3 <eos>")
    assert ex.prompt_len == 14 and ex.label == 1 and tokens(tok, ex.options) == ["0", "3"]


def test_layouts_are_deterministic_and_vary_by_epoch(cache: dict) -> None:
    tok = symbolic_tokenizer()
    r = max(cache["splits"]["train"], key=lambda rec: len(rec["graph"]["edges"]))
    layers = shortest_path_layers(r["graph"]["edges"], r["graph"]["root"], r["graph"]["target"])
    enc = lambda seed, epoch: encode_symbolic(r, "cot", tok, layers, layout_rng(r["idx"], seed, epoch),  # noqa: E731
                                              shuffle_candidates=epoch is not None, relabel=False).seq
    assert enc(0, None) == enc(1, None)                 # the fixed layout ignores the seed
    assert enc(0, 4) == enc(0, 4)                       # a pure function of (seed, epoch)
    assert len({tuple(enc(0, e)) for e in range(20)}) > 1
    labels = Counter(encode_symbolic(r, "no_cot", tok, layers, layout_rng(r["idx"], 0, e), True, False).label
                     for e in range(200))
    assert 70 < labels[0] < 130                         # the candidate order is a coin flip


# ---- the dataset -------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", FMTS)
def test_label_masking_and_candidates(cache: dict, fmt: str) -> None:
    ds = ProsQADataset.from_cache(cache, "train", fmt, 512, "symbolic")
    tok = ds.tokenizer
    for i in range(len(ds)):
        item, enc = ds[i], ds.encoded[i]
        labels = item["labels"]
        assert torch.equal(item["input_ids"], torch.tensor(enc.seq[:-1]))
        assert (labels[: enc.prompt_len - 1] == IGNORE_INDEX).all()          # no loss on the prompt
        assert (labels[enc.prompt_len - 1:] != IGNORE_INDEX).all()
        continuation = tokens(tok, labels[enc.prompt_len - 1:].tolist())
        assert continuation[0] == ("<ans>" if fmt == "no_cot" else "<cot>") and continuation[-1] == "<eos>"
        assert continuation[-3:-1] == ["<ans>", tok.itos[enc.answer[0]]]
        assert labels[item["concept_index"]] == item["options"][item["label"]]   # the collapse position
        assert item["label"] == ds.records[i]["label"]                          # question order


def test_set_epoch_relays_out_only_when_reshuffling(cache: dict) -> None:
    records = cache["splits"]["train"]
    fixed = ProsQADataset(records, symbolic_tokenizer(), "cot", 512, "symbolic")
    moving = ProsQADataset(records, symbolic_tokenizer(), "cot", 512, "symbolic", reshuffle=True)
    before = [e.seq for e in fixed.encoded]
    fixed.set_epoch(0, 3)
    assert [e.seq for e in fixed.encoded] == before
    moving.set_epoch(0, 3)
    again = ProsQADataset(records, symbolic_tokenizer(), "cot", 512, "symbolic", reshuffle=True)
    again.set_epoch(0, 3)
    assert [e.seq for e in moving.encoded] == [e.seq for e in again.encoded]
    assert [e.seq for e in moving.encoded] != before
    assert sorted(map(len, (e.seq for e in moving.encoded))) == sorted(map(len, before))


def test_text_format_is_unchanged(cache: dict) -> None:
    """The text layout still takes candidates, label and answer from the cached record."""
    tok = tokenizer_for(cache, "text")
    for r in all_records(cache):
        enc = build_sequence(r, "no_cot", tok)
        assert enc.options == r["options"] and enc.label == r["label"] and enc.answer == r["answer"]
        assert enc.seq[enc.concept_pos] == r["answer"][r["concept_pos"]]
    with pytest.raises(ValueError, match="symbolic"):
        ProsQADataset(cache["splits"]["train"], tok, "no_cot", 512, "text", reshuffle=True)


# ---- config ------------------------------------------------------------------------------
@pytest.mark.parametrize("override, message", [
    ("data.format=pictures", "data.format"),
    ("data.reshuffle_each_epoch=true", "need data.format=symbolic"),
    ("data.relabel_nodes=true", "need data.format=symbolic"),
    ("model.activation=relu", "model.activation"),
    ("train.weight_decay_params=some", "weight_decay_params"),
    ("train.grad_clip=0", "grad_clip"),
    ("model.dropout=1.0", "model.dropout"),
])
def test_invalid_settings_are_rejected(override: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(EXPERIMENTS / "B1_zhu.yaml", [override])


def test_existing_run_names_are_unchanged() -> None:
    """The new keys sit at their defaults in every existing experiment, so they are left out
    of the hash and no existing run is renamed (values checked against commit 6fcdc1c)."""
    names = {e: load_config(EXPERIMENTS / f"{e}.yaml", ["seed=0"]).run_name
             for e in ("B1", "B2", "B1_zhu", "B2_zhu")}
    assert names == {"B1": "B1_q6_nfull_e50p10_56a1b5_s0", "B2": "B2_q6_nfull_e50p10_011992_s0",
                     "B1_zhu": "B1_zhu_q6_nfull_e300poff_4842b6_s0",
                     "B2_zhu": "B2_zhu_q6_nfull_e300poff_faa986_s0"}


@pytest.mark.parametrize("exp, fmt", [("B1_zhu_sym", "no_cot"), ("B2_zhu_sym", "cot")])
def test_zhu_sym_experiments(exp: str, fmt: str) -> None:
    cfg = load_config(EXPERIMENTS / f"{exp}.yaml", ["seed=0"])
    base = load_config(EXPERIMENTS / f"{exp.removesuffix('_sym')}.yaml", ["seed=0"])
    d, m, t = cfg.data, cfg.model, cfg.train
    assert (d.format, d.fmt, d.reshuffle_each_epoch, d.relabel_nodes, d.train_hops) == \
        ("symbolic", fmt, True, False, "3-4")
    assert (m.n_layers, m.n_heads, m.d_model, m.dropout, m.tie_embeddings, m.activation) == \
        (2, 12, 768, 0.1, True, "gelu_tanh")
    assert (t.batch_size, tuple(t.betas), t.weight_decay, t.weight_decay_params, t.grad_clip) == \
        (256, (0.9, 0.999), 0.01, "all", None)
    assert (t.lr, t.lr_schedule, t.warmup_steps, t.max_epochs, t.patience) == (1e-4, "constant", 0, 300, "off")
    assert cfg.run_name.startswith(f"{exp}_q6_nfull_e300poff_") and config_hash(cfg) != config_hash(base)
    flipped = load_config(EXPERIMENTS / f"{exp}.yaml", ["seed=0", "data.relabel_nodes=true"])
    assert config_hash(flipped) != config_hash(cfg)


# ---- model and optimiser -----------------------------------------------------------------
def test_tied_head_and_tanh_gelu() -> None:
    cfg = load_config(EXPERIMENTS / "B1_zhu_sym.yaml", ["model.n_heads=2", "model.n_qubits=3"]).model
    model = build_model(cfg, 42)
    assert model.head.out.weight is model.tok.weight and model.head.out.bias is None
    assert model.blocks[0].mlp.act.approximate == "tanh"
    untied = build_model(load_config(EXPERIMENTS / "B1_zhu.yaml", ["model.n_heads=2", "model.n_qubits=3"]).model, 42)
    assert untied.head.out.bias is not None and untied.blocks[0].mlp.act.approximate == "none"
    # the shared matrix is counted once: untied has an extra V x d head weight and V biases
    assert count_real_params(untied) - count_real_params(model) == 42 * cfg.d_model + 42


def test_weight_decay_on_all_parameters() -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    tied = list(model.parameters())
    groups = param_groups(model, 0.01, "all")
    assert [len(g["params"]) for g in groups] == [len(tied), 0] and groups[0]["weight_decay"] == 0.01
    groups = param_groups(model, 0.01, "matrices")
    assert [len(g["params"]) for g in groups] == [1, 3]


# ---- training and evaluation -------------------------------------------------------------
def sym_cfg(fake_cfg: Config, root: Path, fmt: str = "cot", **train_kw) -> Config:
    """A tiny symbolic run on the fake problems with the zhu_sym settings (dropout, tied
    head, tanh GELU, decay on all parameters, no clipping, per-epoch re-layout)."""
    cfg = copy.deepcopy(fake_cfg)
    cfg.exp_id = "tinysym"
    cfg.paths.root = str(root)
    cfg.data.fmt, cfg.data.format, cfg.data.reshuffle_each_epoch = fmt, "symbolic", True
    m = cfg.model
    m.n_qubits, m.n_heads, m.n_layers, m.dropout, m.tie_embeddings, m.activation = 3, 2, 2, 0.1, True, "gelu_tanh"
    t = cfg.train
    t.batch_size, t.max_epochs, t.warmup_steps, t.lr, t.log_every, t.patience = 2, 4, 0, 1e-2, 1, "off"
    t.lr_schedule, t.betas, t.weight_decay_params, t.grad_clip = "constant", [0.9, 0.999], "all", None
    for key, value in train_kw.items():
        setattr(t, key, value)
    validate(cfg)
    return cfg


@pytest.mark.parametrize("stop_at", [2, 3])   # at an epoch boundary, and mid-epoch
def test_symbolic_resume_is_bit_identical(fake_cfg, tmp_path, stop_at) -> None:
    """Re-laid-out data and dropout must both survive a resume exactly."""
    straight = sym_cfg(fake_cfg, tmp_path / "a")
    final_a = train(straight, quiet=True)
    interrupted = sym_cfg(fake_cfg, tmp_path / "b", stop_after_steps=stop_at)
    assert train(interrupted, quiet=True)["status"] == "paused"
    final_b = train(sym_cfg(fake_cfg, tmp_path / "b"), quiet=True)
    log = lambda cfg: [(r["step"], r["loss"], r["grad_norm"])  # noqa: E731
                       for r in read_csv(resolve_paths(cfg.paths).results / cfg.run_name / "train_log.csv")]
    assert len(log(straight)) == 8 and log(straight) == log(interrupted)
    ckpt = lambda cfg: load_checkpoint(resolve_paths(cfg.paths).run_dir(cfg.run_name) / "last.pt")  # noqa: E731
    a, b = ckpt(straight)["model"], ckpt(interrupted)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert final_a["metrics"] == final_b["metrics"]


def test_training_sees_new_layouts_each_epoch(fake_cfg, tmp_path, monkeypatch) -> None:
    seen: list[tuple[int, ...]] = []
    original = ProsQADataset.__getitem__

    def spy(self, i):
        item = original(self, i)
        if self.reshuffle and item["idx"] == 0:
            seen.append(tuple(item["input_ids"].tolist()))
        return item
    monkeypatch.setattr(ProsQADataset, "__getitem__", spy)
    cfg = sym_cfg(fake_cfg, tmp_path, max_epochs=6)
    trainer = Trainer(cfg, quiet=True)
    assert trainer.data.train_fixed is not None and not trainer.data.train_fixed.reshuffle
    assert trainer.data.by_name("train") is trainer.data.train_fixed   # eval on train: fixed layout
    trainer.run()
    assert len(seen) == 6 and len(set(seen)) > 1


@pytest.mark.parametrize("fmt", FMTS)
def test_symbolic_evaluation_reports_rule_metrics(fake_cfg, tmp_path, fmt) -> None:
    cfg = sym_cfg(fake_cfg, tmp_path, fmt=fmt)
    trainer = Trainer(cfg, quiet=True)
    ds = trainer.data.valid
    result = evaluate(trainer.model, ds, torch.device("cpu"), max_len=cfg.model.max_len)
    m = result.metrics
    assert m["n"] == len(ds) and 0 <= m["acc"] <= 1
    rule = [fewer_parents_rule(r["graph"]) for r in ds.records]
    assert m["rule_acc"] == pytest.approx(sum(rule) / len(rule))
    assert m["n_rule_wrong"] == rule.count(0.0)
    wrong = [row for row in result.rows if row["rule_correct"] == 0.0]
    assert m["acc_rule_wrong"] == (sum(r["correct"] for r in wrong) / len(wrong) if wrong else None)
    for row, enc in zip(result.rows, ds.encoded):
        assert {row["option_0"], row["option_1"]} <= set(symbolic_vocab()[8:8 + MAX_NODES])
        assert row["label"] == enc.label
    if fmt == "cot":
        assert m["forced_end_rate"] is not None


def test_symbolic_smoke_run_learns_the_training_set(fake_cfg, tmp_path) -> None:
    """Without re-layout or dropout, a tiny symbolic model fits the 4 fake problems."""
    cfg = sym_cfg(fake_cfg, tmp_path, fmt="no_cot", max_epochs=60, lr=3e-3, eval_split="train")
    cfg.data.reshuffle_each_epoch, cfg.model.dropout = False, 0.0
    validate(cfg)
    final = train(cfg, quiet=True)
    assert final["metrics"]["train"]["acc"] == 1.0
