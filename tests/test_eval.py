"""Tests for the evaluation protocol (CLAUDE.md section 5)."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from qair.config import ModelConfig
from qair.data.dataset import ProsQADataset
from qair.data.preprocess import load_or_build
from qair.data.tokenizer import WordTokenizer
from qair.eval import (
    EDGE_BINS,
    NODE_BINS,
    answer_exact_match,
    bin_label,
    breakdown,
    cot_budget,
    evaluate,
    format_metrics,
    generate_cot,
    restricted_collapse,
    shot_accuracy,
)
from qair.models.registry import build_model

CPU = torch.device("cpu")


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------
def test_restricted_collapse_renormalises_over_the_two_candidates() -> None:
    p = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.7, 0.1, 0.1, 0.1]])
    two = restricted_collapse(p.log(), torch.tensor([[1, 3], [2, 0]]))
    assert torch.allclose(two.exp(), torch.tensor([[0.2 / 0.6, 0.4 / 0.6], [0.1 / 0.8, 0.7 / 0.8]]))
    assert torch.allclose(two.exp().sum(-1), torch.ones(2))


def test_answer_exact_match_needs_every_answer_position() -> None:
    logp = torch.full((2, 4, 5), -10.0)
    for t, tok in enumerate([1, 2, 3, 4]):
        logp[:, t, tok] = 0.0                       # argmax sequence 1 2 3 4
    labels = torch.tensor([[-100, 2, 3, 4], [-100, 2, 0, 4]])
    assert answer_exact_match(logp, labels).tolist() == [True, False]


def test_shot_sampling_limits_and_determinism() -> None:
    certain = shot_accuracy(torch.ones(50), [1, 10], repeats=3, seed=0)
    assert certain == {"1": {"mean": 1.0, "std": 0.0}, "10": {"mean": 1.0, "std": 0.0}}
    assert shot_accuracy(torch.zeros(50), [1, 7], 3, 0)["7"]["mean"] == 0.0
    p = torch.rand(2000, generator=torch.Generator().manual_seed(1))
    a = shot_accuracy(p, [1, 2, 1000], repeats=5, seed=3)
    assert a == shot_accuracy(p, [1, 2, 1000], repeats=5, seed=3)
    assert a["1"]["mean"] == pytest.approx(p.mean().item(), abs=0.03)       # one shot = sample once
    assert a["1000"]["mean"] == pytest.approx((p > 0.5).float().mean().item(), abs=0.02)
    # k = 2 with p = 0.5 everywhere: half of the votes tie, the coin settles them -> about 0.5
    assert shot_accuracy(torch.full((4000,), 0.5), [2], 5, 0)["2"]["mean"] == pytest.approx(0.5, abs=0.03)


def test_bins_cover_every_value_and_breakdown_groups() -> None:
    assert [bin_label(v, NODE_BINS) for v in (14, 21, 22, 23, 24, 28)] == \
        ["<=21", "<=21", "22-23", "22-23", ">=24", ">=24"]
    assert [bin_label(v, EDGE_BINS) for v in (16, 33, 34, 38, 39, 63)] == \
        ["<=33", "<=33", "34-38", "34-38", ">=39", ">=39"]
    rows = [{"n_steps": 3, "correct": 1, "exact_match": 0}, {"n_steps": 3, "correct": 0, "exact_match": 0},
            {"n_steps": 5, "correct": 1, "exact_match": 1}]
    assert breakdown(rows, "n_steps") == {"3": {"n": 2, "acc": 0.5, "exact_match": 0.0},
                                          "5": {"n": 1, "acc": 1.0, "exact_match": 1.0}}


def test_cot_budget_keeps_the_sequence_within_max_len() -> None:
    assert cot_budget(prompt_len=10, answer_len=5, max_cot_tokens=128, max_len=512) == 128
    b = cot_budget(prompt_len=380, answer_len=5, max_cot_tokens=128, max_len=512)
    total = 380 + 1 + b + 2 + 5 + 1                  # prompt <cot> chain </cot> <ans> answer <eos>
    assert total - 1 == 512                          # the model input fits exactly


# --------------------------------------------------------------------------------------
# Greedy chain-of-thought generation, with stub models
# --------------------------------------------------------------------------------------
TOK = WordTokenizer.build(["a b c"])


class Stub(nn.Module):
    """Predicts `token` at every position, or `</cot>` once position >= `stop_at`."""

    def __init__(self, token: int, stop_at: int | None = None) -> None:
        super().__init__()
        self.token, self.stop_at = token, stop_at

    def forward(self, idx: torch.Tensor, targets=None):
        B, T = idx.shape
        nxt = torch.full((B, T), self.token)
        if self.stop_at is not None:
            nxt[:, self.stop_at - 1:] = TOK.end_cot_id   # output at position t predicts t + 1
        return torch.log_softmax(torch.nn.functional.one_hot(nxt, len(TOK.itos)).float() * 20, -1), None


PROMPTS = [[TOK.bos_id, TOK.stoi["a"]], [TOK.bos_id, TOK.stoi["a"], TOK.stoi["b"], TOK.stoi["c"]]]


def test_generation_stops_naturally_at_end_of_cot() -> None:
    chains, forced = generate_cot(Stub(TOK.end_cot_id), PROMPTS, [8, 8], TOK, CPU)
    assert chains == [[], []] and forced == [False, False]


@pytest.mark.parametrize("early", ["<ans>", "<eos>"])
def test_answer_or_eos_before_end_of_cot_is_a_forced_ending(early: str) -> None:
    chains, forced = generate_cot(Stub(TOK.stoi[early]), PROMPTS, [8, 8], TOK, CPU)
    assert chains == [[], []] and forced == [True, True]


def test_budget_forces_the_end_per_row() -> None:
    word = TOK.stoi["b"]
    chains, forced = generate_cot(Stub(word), PROMPTS, [3, 5], TOK, CPU)
    assert chains == [[word] * 3, [word] * 5] and forced == [True, True]


def test_rows_of_different_lengths_keep_their_own_write_position() -> None:
    """The stub ends the chain at absolute position 9, so rows whose prompts differ in
    length generate different numbers of tokens; padding must not leak between rows."""
    word = TOK.stoi["c"]
    chains, forced = generate_cot(Stub(word, stop_at=9), PROMPTS, [20, 20], TOK, CPU)
    starts = [len(p) + 1 for p in PROMPTS]           # prompt + <cot>
    assert chains == [[word] * (9 - s) for s in starts] and forced == [False, False]


# --------------------------------------------------------------------------------------
# Full evaluation on the fake data
# --------------------------------------------------------------------------------------
@pytest.fixture
def fake_data(fake_cfg):
    return load_or_build(fake_cfg).cache


def tiny_model(vocab: int) -> nn.Module:
    torch.manual_seed(0)
    return build_model(ModelConfig(n_qubits=3, n_heads=2, n_layers=2, max_len=512), vocab).eval()


def test_teacher_forced_collapse_equals_the_forced_prefix_protocol(fake_data) -> None:
    """no_cot: running `<bos> question <ans> <entity> is a` on its own and reading the last
    position gives the same distribution as the batched teacher-forced pass (causality)."""
    ds = ProsQADataset.from_cache(fake_data, "train", "no_cot", 512)
    model = tiny_model(len(ds.tokenizer.itos))
    result = evaluate(model, ds, CPU, batch_size=3)
    for i, row in enumerate(result.rows):
        item = ds[i]
        prefix = item["input_ids"][: item["concept_index"] + 1]
        assert ds.tokenizer.decode(prefix[-3:]).endswith("is a")
        assert int(prefix[-4]) == ds.tokenizer.ans_id and int(prefix[-3]) == ds.records[i]["answer"][0]
        logp, _ = model(prefix.unsqueeze(0))
        two = restricted_collapse(logp[:, -1], item["options"].unsqueeze(0))[0]
        assert two.exp()[item["label"]].item() == pytest.approx(row["p_gold"], abs=1e-5)
        assert row["pred"] == int(two.argmax())


@pytest.mark.parametrize("fmt", ["no_cot", "cot"])
def test_evaluate_reports_every_metric(fake_data, fmt: str) -> None:
    ds = ProsQADataset.from_cache(fake_data, "valid", fmt, 512)
    result = evaluate(tiny_model(len(ds.tokenizer.itos)), ds, CPU, batch_size=1,
                      max_cot_tokens=4, shots=[1, 10], shot_repeats=2)
    m = result.metrics
    assert m["n"] == len(result.rows) == 2
    assert 0 <= m["acc"] <= 1 and 0 <= m["exact_match"] <= 1 and m["nll2"] > 0 and m["lm_loss"] > 0
    assert set(m["shots"]) == {"1", "10"}
    assert sum(v["n"] for v in m["by_steps"].values()) == 2
    if fmt == "cot":
        assert 0 <= m["forced_end_rate"] <= 1
        assert all(r["cot_tokens"] <= 4 for r in result.rows)
    else:
        assert m["forced_end_rate"] is None and all(r["cot_tokens"] == 0 for r in result.rows)


def test_evaluate_does_not_depend_on_batch_size(fake_data) -> None:
    ds = ProsQADataset.from_cache(fake_data, "train", "cot", 512)
    model = tiny_model(len(ds.tokenizer.itos))
    a = evaluate(model, ds, CPU, batch_size=1, max_cot_tokens=6)
    b = evaluate(model, ds, CPU, batch_size=4, max_cot_tokens=6)
    assert [r["cot"] for r in a.rows] == [r["cot"] for r in b.rows]
    assert [r["p_gold"] for r in a.rows] == pytest.approx([r["p_gold"] for r in b.rows], abs=1e-5)
    assert a.metrics["lm_loss"] == pytest.approx(b.metrics["lm_loss"], rel=1e-5)


def test_rule_subsets_partition_the_problems_the_rule_does_not_get_right(fake_data) -> None:
    """acc_rule_not_right covers exactly the rule-wrong and rule-tie problems (2026-12-12)."""
    ds = ProsQADataset.from_cache(fake_data, "train", "no_cot", 512)
    result = evaluate(tiny_model(len(ds.tokenizer.itos)), ds, CPU)
    m, rows = result.metrics, result.rows
    wrong = [r for r in rows if r["rule_correct"] == 0.0]
    tie = [r for r in rows if r["rule_correct"] == 0.5]
    assert (m["n_rule_wrong"], m["n_rule_tie"]) == (len(wrong), len(tie))
    assert m["n_rule_not_right"] == len(wrong) + len(tie) > 0
    expected = sum(r["correct"] for r in wrong + tie) / (len(wrong) + len(tie))
    assert m["acc_rule_not_right"] == pytest.approx(expected)
    assert (m["acc_rule_tie"] is None) == (not tie)
    assert "rule not right" in format_metrics("train", m)


def test_quantum_model_is_evaluated_with_the_same_protocol(fake_data) -> None:
    """The restricted two-candidate collapse works unchanged on the Born-rule head."""
    ds = ProsQADataset.from_cache(fake_data, "valid", "no_cot", 512)
    torch.manual_seed(0)
    model = build_model(ModelConfig(name="quantum_gpt", n_qubits=3, n_heads=2, n_layers=2), len(ds.tokenizer.itos))
    result = evaluate(model.eval(), ds, CPU, batch_size=1, shots=[1, 10], shot_repeats=2)
    assert 0 <= result.metrics["acc"] <= 1 and result.metrics["nll2"] > 0
    assert all(0 < r["p_gold"] < 1 for r in result.rows)
