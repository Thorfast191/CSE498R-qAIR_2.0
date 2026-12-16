"""T1, retrieval: the Stage B control task (CLAUDE.md section 7; predicted Q1 ≈ A5).

A problem is P facts (k HAS v) with distinct keys and distinct values (a symbol may be a
key in one fact and a value in another, never both in the same fact), a query key, and
K = 4 candidates: the queried fact's value and the values of 3 other facts. The answer
is the queried fact's value. No candidate is the query symbol, and the distractor
candidates are drawn among values that are also a key exactly when the answer is, so
every candidate has the same number of mentions (1 or 2) and mention counts carry no
signal. (Without that match the answer is slightly more often also a key: distractor
values avoid two keys, their own and the query, the answer only its own.)

Strata: P ∈ {8, 16, 32} (equal shares); OOD: P = 64 (every symbol is then a key).
"""
from __future__ import annotations

import random

from qair.tasks.core import N_SYMBOLS, Problem

name = "t1"
version = 1
strata = (8, 16, 32)
ood_strata = (64,)
N_TEST = 5_000
OOD_KNOBS: dict = {}
N_CANDIDATES = 4


def generate(rng: random.Random, stratum: int, n_candidates: int = N_CANDIDATES) -> Problem:
    """One T1 problem with P = `stratum` facts."""
    n_facts = stratum
    if not n_candidates <= n_facts <= N_SYMBOLS:
        raise ValueError(f"need {n_candidates} <= P <= {N_SYMBOLS}, got P = {n_facts}")
    while True:
        keys = rng.sample(range(N_SYMBOLS), n_facts)
        values = rng.sample(range(N_SYMBOLS), n_facts)
        if any(k == v for k, v in zip(keys, values)):      # never a fact's own key
            continue
        q = rng.randrange(n_facts)
        query, answer = keys[q], values[q]
        is_key = set(keys)
        others = [values[i] for i in range(n_facts)
                  if i != q and values[i] != query and (values[i] in is_key) == (answer in is_key)]
        if len(others) >= n_candidates - 1:
            break
    candidates = [answer, *rng.sample(others, n_candidates - 1)]
    status = ["answer"] + ["other value"] * (n_candidates - 1)
    order = list(range(n_candidates))
    rng.shuffle(order)
    facts = [(k, "HAS", v) for k, v in zip(keys, values)]
    rng.shuffle(facts)
    return Problem(task=name, facts=tuple(facts), query=query,
                   candidates=tuple(candidates[i] for i in order), answer=answer,
                   stratum=n_facts, status=tuple(status[i] for i in order))


def solve(p: Problem) -> int:
    """The value of the fact whose key is the query (exactly one such fact)."""
    values = [v for k, r, v in p.facts if k == p.query and r == "HAS"]
    if len(values) != 1:
        raise AssertionError(f"query {p.query} is the key of {len(values)} facts")
    if values[0] not in p.candidates:
        raise AssertionError("the queried value is not among the candidates")
    return values[0]


def heuristics(p: Problem) -> dict[str, float]:
    """Expected accuracy of each reasoning-free rule on this problem (ties split evenly)."""
    k = len(p.candidates)
    mentions = {c: sum(c in (s, o) for s, _, o in p.facts) for c in p.candidates}
    last = {c: max(i for i, (s, _, o) in enumerate(p.facts) if c in (s, o)) for c in p.candidates}
    return {"random": 1 / k, "most mentioned": _argmax_share(mentions, p.answer),
            "mentioned last": _argmax_share(last, p.answer)}


def floors(stratum: int, n_candidates: int = N_CANDIDATES) -> dict[str, float]:
    """The expected accuracy of each heuristic (all at chance by design)."""
    return {"random": 1 / n_candidates, "most mentioned": 1 / n_candidates, "mentioned last": 1 / n_candidates}


def surface_features(p: Problem) -> list[list[float]]:
    """Per candidate, features that need no reasoning: mentions as subject and as object,
    the mean and last position of its mentions, and its position in the candidate list."""
    n = len(p.facts)
    rows = []
    for j, c in enumerate(p.candidates):
        where = [i for i, (s, _, o) in enumerate(p.facts) if c in (s, o)]
        rows.append([sum(s == c for s, _, _ in p.facts), sum(o == c for _, _, o in p.facts),
                     sum(where) / len(where) / n, max(where) / n, j / len(p.candidates)])
    return rows


def _argmax_share(score: dict[int, float], answer: int) -> float:
    best = max(score.values())
    winners = [c for c, v in score.items() if v == best]
    return (answer in winners) / len(winners)
