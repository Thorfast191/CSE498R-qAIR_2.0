"""Stage B task generators, splits, encodings and the slot input (CLAUDE.md section 7)."""
from __future__ import annotations

import random
from collections import Counter

import pytest
import torch

from qair.config import ModelConfig
from qair.models.registry import build_model
from qair.tasks import elimination, elimination_v1, get_task, retrieval
from qair.tasks.core import (CAND, NONE, QUERY, SYMBOL_OFFSET, TOKENS, VOCAB_SIZE, build_suite, by_stratum,
                             collate, encode, exact_key, relayout, sym)
from qair.utils.params import count_real_params, relative_gap


def problems(task, n: int = 400, seed: int = 0, **knobs):
    rng = random.Random(seed)
    strata = task.strata if not knobs.get("n_candidates") else task.ood_strata
    return [task.generate(rng, strata[i % len(strata)], **knobs) for i in range(n)]


def test_vocabulary_is_fixed_and_symbols_follow_the_specials() -> None:
    assert VOCAB_SIZE == len(TOKENS) == 7 + 3 + 64 and len(set(TOKENS)) == VOCAB_SIZE
    assert TOKENS[sym(0)] == "s0" and TOKENS[sym(63)] == "s63" and sym(0) == SYMBOL_OFFSET
    with pytest.raises(ValueError):
        sym(64)


# ------------------------------------------------------------------------------- T1
@pytest.mark.parametrize("n_facts", [8, 16, 32, 64])
def test_retrieval_problems_have_one_answer_and_no_mention_signal(n_facts: int) -> None:
    rng = random.Random(n_facts)
    for _ in range(200):
        p = retrieval.generate(rng, n_facts)
        keys, values = [k for k, _, _ in p.facts], [v for _, _, v in p.facts]
        assert len(p.facts) == n_facts and len(set(keys)) == len(set(values)) == n_facts
        assert all(k != v for k, _, v in p.facts) and p.query in keys
        assert len(p.candidates) == 4 and p.query not in p.candidates
        assert all(values.count(c) == 1 for c in p.candidates)
        assert len({keys.count(c) for c in p.candidates}) == 1           # same mentions for every candidate
        assert retrieval.solve(p) == p.answer
        assert all(h == pytest.approx(0.25) for name, h in retrieval.heuristics(p).items() if name != "mentioned last")


# ------------------------------------------------------------------------------- T3
@pytest.mark.parametrize("knobs", [{}, {"n_candidates": 10}, {"n_extra": 6}])
def test_elimination_problems_follow_the_design(knobs: dict) -> None:
    for p in problems(elimination, **knobs):
        holder = elimination.holder_of(p)
        evidence_by_prop = Counter(s for s, r, _ in p.facts if r != "HAS")
        assert all(n == 1 for n in evidence_by_prop.values())               # one evidence fact per property
        assert set(evidence_by_prop) == set(holder)                         # every property has one holder
        assert Counter(o for _, r, o in p.facts if r == "HAS") == Counter(set(holder))
        for c in p.candidates:                                              # one FITS and one EXCLUDES each
            assert sorted(elimination.candidate_facts(p, c)) == ["EXCLUDES", "FITS"]
        ev = elimination.evidence(p)
        expected = {"answer": (True, False), "decoy": (True, True), "unsupported": (False, False),
                    "excluded-only": (False, True)}
        assert all(ev[c] == expected[s] for c, s in zip(p.candidates, p.status))
        counts = Counter(p.status)
        assert counts["decoy"] == p.stratum and counts["excluded-only"] == 2 and counts["unsupported"] >= 2
        assert elimination.solve(p) == p.answer
        k = len(p.candidates)
        floors, h = elimination.floors(p.stratum, n_candidates=k), elimination.heuristics(p)
        for name in floors:
            if name in elimination.UPPER_BOUNDS:
                assert h[name] <= floors[name] + 1e-9, name
            elif name != "mentioned last":
                assert h[name] == pytest.approx(floors[name]), name


def test_elimination_length_and_candidates_are_fixed_across_doses() -> None:
    ps = problems(elimination)
    assert {len(p.facts) for p in ps} == {32} and {len(p.candidates) for p in ps} == {8}
    assert {p.stratum for p in ps} == {0, 1, 2, 3}


def test_version_1_is_kept_and_shows_the_counting_flaw() -> None:
    """The pre-registered design (record only): at d = 3 the relation-blind count of held
    facts identifies the answer."""
    rng = random.Random(0)
    for _ in range(50):
        p = elimination_v1.generate(rng, 3)
        assert elimination_v1.solve(p) == p.answer
        assert elimination_v1.heuristics(p)["held-fact count (relation-blind)"] == 1.0


# ------------------------------------------------------------------------------- splits
@pytest.mark.parametrize("name", ["t1", "t3"])
def test_suite_is_nested_balanced_disjoint_and_reproducible(name: str) -> None:
    task = get_task(name)
    a = build_suite(task, n_train=1200, n_valid=240, n_test=240, n_ood=120)
    b = build_suite(task, n_train=1200, n_valid=240, n_test=240, n_ood=120)
    assert [exact_key(p) for p in a.splits["test"]] == [exact_key(p) for p in b.splits["test"]]
    assert a.train_set(600) == a.splits["train"][:600]
    counts = {s: len(ps) for s, ps in by_stratum(a.train_set(600)).items()}
    assert max(counts.values()) - min(counts.values()) <= 1 and set(counts) == set(task.strata)
    keys = [{exact_key(p) for p in ps} for ps in a.splits.values()]
    assert sum(map(len, keys)) == len(set().union(*keys))             # no problem in two splits
    assert {p.stratum for p in a.splits["ood"]} == set(task.ood_strata)


def test_relayout_keeps_the_problem() -> None:
    rng = random.Random(1)
    for p in problems(elimination, 50):
        q = relayout(p, rng)
        assert exact_key(q) == exact_key(p) and elimination.solve(q) == p.answer
        assert dict(zip(q.candidates, q.status)) == dict(zip(p.candidates, p.status))


# ------------------------------------------------------------------------------- encodings
def test_slot_and_token_encodings() -> None:
    p = retrieval.generate(random.Random(0), 8)
    slots, tokens = encode(p, "slots"), encode(p, "tokens")
    assert len(slots.ids) == 1 + 8 + 1 + 4 + 1 and len(tokens.ids) == 1 + 4 * 8 + 2 + 1 + 4 + 1
    assert slots.ids[1 + 8] == (sym(p.query), QUERY, NONE) and slots.ids[-2][1] == CAND
    assert slots.target == tokens.target == sym(p.answer) and slots.candidate_ids == [sym(c) for c in p.candidates]
    batch = collate([encode(q, "slots") for q in problems(retrieval, 5)], "slots")
    rows = torch.arange(5)
    assert (batch["labels"][rows, batch["answer_pos"]] == batch["options"][rows, batch["gold"]]).all()
    assert ((batch["labels"] != -100).sum(1) == 1).all()


def test_slot_input_distinguishes_subject_from_object_and_checks_its_shape() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(name="softmax_gpt", n_qubits=3, n_heads=2, n_layers=1, max_len=16, input_slots=3)
    model = build_model(cfg, VOCAB_SIZE).eval()
    a, b = sym(1), sym(2)
    fwd = torch.tensor([[[a, SYMBOL_OFFSET - 2, b]]])
    rev = torch.tensor([[[b, SYMBOL_OFFSET - 2, a]]])
    assert not torch.allclose(model(fwd)[0], model(rev)[0])
    with pytest.raises(ValueError, match="input_slots"):
        model(torch.tensor([[a, b]]))


@pytest.mark.parametrize("name", ["quantum_gpt", "softmax_gpt"])
def test_both_models_take_slot_batches(name: str) -> None:
    cfg = ModelConfig(name=name, n_qubits=3, n_heads=2, n_layers=1, max_len=64, input_slots=3)
    model = build_model(cfg, VOCAB_SIZE)
    batch = collate([encode(p, "slots") for p in problems(elimination, 4)], "slots")
    _, loss = model(batch["input_ids"], batch["labels"])
    loss.backward()
    assert torch.isfinite(loss)


def test_a5_is_matched_to_q1_at_the_stage_b_shape() -> None:
    shape = dict(n_qubits=5, n_heads=4, n_layers=4, input_slots=3, tie_embeddings=True, activation="gelu_tanh")
    q1 = count_real_params(build_model(ModelConfig(name="quantum_gpt", **shape), VOCAB_SIZE))
    a5 = count_real_params(build_model(ModelConfig(name="softmax_gpt", match_params_to="quantum_gpt", **shape),
                                       VOCAB_SIZE))
    assert relative_gap(a5, q1) <= 0.01
