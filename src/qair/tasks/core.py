"""Synthetic hypothesis suite (Stage B, CLAUDE.md section 7): the vocabulary, the problem
type, the two encodings and the splits shared by every task.

A problem is a set of facts (subject, relation, object) over abstract symbols, a queried
symbol, K candidate symbols and the answer: exactly one candidate, checked by the task's
solver when the problem is generated. Each problem draws its symbols at random from a pool
of 64, so no symbol has a fixed role and the answer has to be read from the facts.

Two encodings of the same problem (the answer symbol is the target at the last position):
  slots  (the main input, decision D3): one item per position, each three token ids
         (subject, relation, object), embedded as the sum of three tables:
           (·,<bos>,·)  facts...  (q,<query>,·)  (c1,<cand>,·) ... (cK,<cand>,·)  (·,<ans>,·)
  tokens (the robustness check): <bos> s r o | s r o | ... <query> q <cand> c1 ... cK <ans>

Two layouts (amendment A-5): "random" (above: the facts in their random order) and
"blocked", the easier fallback for T3 calibration: the query right after the start, then
the HAS facts, then the other facts, each block in its random order, then the candidates.

Two query positions (`query_position`, a diagnostic of 2026-12-17): "separate" (above: the
query before the candidates, the answer read at its own <ans> item) and "answer": no <ans>
item, the query is the last item and the answer is read there, so finding the queried
symbol's facts is one attention step from the answer position, not two composed ones:
  slots   (·,<bos>,·)  facts...  (c1,<cand>,·) ... (cK,<cand>,·)  (q,<query>,·)
  tokens  <bos> s r o | ... <cand> c1 ... cK <query> q

Splits (`build_suite`): one training set of the largest size, whose prefixes are the
smaller sets (nested: 2k inside 8k inside 32k), and valid, test and OOD sets, each from its
own generator seed. Problems are generated round-robin over the task's strata (dose or
size levels), so every prefix is balanced. Duplicates are removed by exact content (the
same facts, query and candidates, in any order); see `exact_key` for why not by structure.
"""
from __future__ import annotations

import hashlib
import random
import zlib
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Protocol, Sequence

import torch

from qair.models.skeleton import IGNORE_INDEX

# --------------------------------------------------------------------------------------
# Vocabulary (fixed; shared by every task and both encodings)
# --------------------------------------------------------------------------------------
SPECIALS = ("<pad>", "<none>", "<bos>", "<query>", "<cand>", "<ans>", "|")
RELATIONS = ("HAS", "FITS", "EXCLUDES")
N_SYMBOLS = 64
TOKENS = SPECIALS + RELATIONS + tuple(f"s{i}" for i in range(N_SYMBOLS))
TOKEN_ID = {token: i for i, token in enumerate(TOKENS)}
VOCAB_SIZE = len(TOKENS)
PAD, NONE, BOS, QUERY, CAND, ANS, SEP = (TOKEN_ID[t] for t in SPECIALS)
SYMBOL_OFFSET = len(SPECIALS) + len(RELATIONS)
FORMATS = ("slots", "tokens")


def sym(s: int) -> int:
    """Token id of symbol s (0 <= s < N_SYMBOLS)."""
    if not 0 <= s < N_SYMBOLS:
        raise ValueError(f"symbol {s} outside the pool of {N_SYMBOLS}")
    return SYMBOL_OFFSET + s


def rel(name: str) -> int:
    """Token id of a relation name."""
    return TOKEN_ID[name]


# --------------------------------------------------------------------------------------
# Problems
# --------------------------------------------------------------------------------------
Fact = tuple[int, str, int]          # (subject symbol, relation, object symbol)


@dataclass(frozen=True)
class Problem:
    """One generated problem, in its stored (generation-time random) order.

    `stratum` is the task's dose or size level (T1: the number of facts P; T3: the number
    of decoys d). `status` gives each candidate's role in the generator (same order as
    `candidates`), for per-status analysis; it is never shown to a model.
    """

    task: str
    facts: tuple[Fact, ...]
    query: int
    candidates: tuple[int, ...]
    answer: int
    stratum: int
    status: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        if self.candidates.count(self.answer) != 1:
            raise ValueError("the answer must be exactly one of the candidates")
        if self.status and len(self.status) != len(self.candidates):
            raise ValueError("status needs one entry per candidate")

    @property
    def answer_index(self) -> int:
        return self.candidates.index(self.answer)


def exact_key(p: Problem) -> tuple:
    """Content of a problem up to the order of its facts and candidates.

    Duplicates are removed with this key, not with a key up to symbol renaming: every T1
    problem with the same P has the same structure up to renaming, and T3 has only about a
    thousand distinct structures per dose, so splits necessarily share structures. What is
    held out is the binding of symbols (new symbols in new roles), which the model can only
    handle by reading the facts. OOD sets (more facts, more candidates) give new structures.
    """
    return (p.task, tuple(sorted(p.facts)), p.query, tuple(sorted(p.candidates)), p.answer)


def relayout(p: Problem, rng: random.Random) -> Problem:
    """The same problem with its facts and candidates in a new random order (training
    re-layout each epoch, as a pure function of the rng's seed)."""
    facts = list(p.facts)
    rng.shuffle(facts)
    order = list(range(len(p.candidates)))
    rng.shuffle(order)
    return replace(p, facts=tuple(facts), candidates=tuple(p.candidates[i] for i in order),
                   status=tuple(p.status[i] for i in order) if p.status else ())


# --------------------------------------------------------------------------------------
# Encodings
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Encoded:
    """Model input of one problem. `ids` is a list of token ids (tokens format) or of
    (subject, relation, object) triples (slots format); the target is at the last position."""

    ids: list
    target: int
    candidate_ids: list[int]


LAYOUTS = ("random", "blocked")
QUERY_POSITIONS = ("separate", "answer")


def encode(p: Problem, fmt: str, layout: str = "random", query_position: str = "separate") -> Encoded:
    """Encode a problem in its stored order, in one of the two formats, layouts and query
    positions (see the module docstring). The blocked layout keeps the stored order within
    each block; with query_position="answer" the query is always last."""
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}; expected one of {LAYOUTS}")
    if query_position not in QUERY_POSITIONS:
        raise ValueError(f"unknown query position {query_position!r}; expected one of {QUERY_POSITIONS}")
    cand_ids = [sym(c) for c in p.candidates]
    facts = list(p.facts)
    if layout == "blocked":
        facts = [f for f in facts if f[1] == "HAS"] + [f for f in facts if f[1] != "HAS"]
    at_answer = query_position == "answer"
    query_first = layout == "blocked" and not at_answer
    if fmt == "slots":
        query = [(sym(p.query), QUERY, NONE)]
        items = [(NONE, BOS, NONE)] + (query if query_first else [])
        items += [(sym(s), rel(r), sym(o)) for s, r, o in facts]
        items += [] if query_first or at_answer else query
        items += [(c, CAND, NONE) for c in cand_ids]
        items += query if at_answer else [(NONE, ANS, NONE)]
        return Encoded(items, sym(p.answer), cand_ids)
    if fmt == "tokens":
        query = [QUERY, sym(p.query)]
        ids = [BOS] + (query if query_first else [])
        for s, r, o in facts:
            ids += [sym(s), rel(r), sym(o), SEP]
        ids += [] if query_first or at_answer else query
        ids += [CAND, *cand_ids] + (query if at_answer else [ANS])
        return Encoded(ids, sym(p.answer), cand_ids)
    raise ValueError(f"unknown format {fmt!r}; expected one of {FORMATS}")


def collate(encoded: Sequence[Encoded], fmt: str) -> dict[str, torch.Tensor]:
    """Right-padded batch: `input_ids` (B, T) or (B, T, 3), `labels` (B, T) with the answer
    at each sequence's last real position and -100 elsewhere, `options` (B, K) candidate
    token ids, `answer_pos` (B,) the last real position, `gold` (B,) the answer's index
    among the options, `lengths` (B,) the number of real positions."""
    T = max(len(e.ids) for e in encoded)
    B = len(encoded)
    shape = (B, T, 3) if fmt == "slots" else (B, T)
    fill = PAD if fmt == "tokens" else NONE
    ids = torch.full(shape, fill, dtype=torch.long)
    if fmt == "slots":
        ids[:, :, 1] = PAD                      # padding items: (<none>, <pad>, <none>)
    labels = torch.full((B, T), IGNORE_INDEX, dtype=torch.long)
    pos = torch.empty(B, dtype=torch.long)
    for i, e in enumerate(encoded):
        n = len(e.ids)
        ids[i, :n] = torch.tensor(e.ids, dtype=torch.long)
        labels[i, n - 1] = e.target
        pos[i] = n - 1
    options = torch.tensor([e.candidate_ids for e in encoded], dtype=torch.long)
    gold = torch.tensor([e.candidate_ids.index(e.target) for e in encoded], dtype=torch.long)
    return {"input_ids": ids, "labels": labels, "options": options, "answer_pos": pos, "gold": gold,
            "lengths": pos + 1}


# --------------------------------------------------------------------------------------
# Tasks and splits
# --------------------------------------------------------------------------------------
class Task(Protocol):
    """What every task module provides (see qair.tasks.retrieval, qair.tasks.elimination)."""

    name: str
    version: int
    strata: tuple[int, ...]
    ood_strata: tuple[int, ...]

    def generate(self, rng: random.Random, stratum: int, **knobs) -> Problem: ...
    def solve(self, p: Problem) -> int: ...
    def heuristics(self, p: Problem) -> dict[str, float]: ...
    def floors(self, stratum: int, **knobs) -> dict[str, float]: ...
    def surface_features(self, p: Problem) -> list[list[float]]: ...


SPLITS = ("train", "valid", "test", "ood")


def split_seed(task: Task, split: str, base_seed: int = 0) -> int:
    """A stable seed per (task, version, split, base seed): every split has its own."""
    return zlib.crc32(f"{task.name}:v{task.version}:{split}:{base_seed}".encode())


def generate_split(task: Task, n: int, seed: int, strata: Sequence[int], **knobs) -> list[Problem]:
    """n problems, round-robin over the strata, each checked by the task's solver."""
    rng = random.Random(seed)
    problems = []
    for i in range(n):
        p = task.generate(rng, strata[i % len(strata)], **knobs)
        if task.solve(p) != p.answer:
            raise AssertionError(f"{task.name}: the solver disagrees with the generator on problem {i}")
        problems.append(p)
    return problems


@dataclass
class Suite:
    """All splits of one task. `train` has the largest size; `train_set(n)` gives a nested
    prefix. `removed` counts the duplicates dropped from each split."""

    task: str
    splits: dict[str, list[Problem]]
    removed: dict[str, int]

    def train_set(self, n: int) -> list[Problem]:
        if n > len(self.splits["train"]):
            raise ValueError(f"only {len(self.splits['train'])} training problems were generated")
        return self.splits["train"][:n]


def build_suite(task: Task, *, n_train: int = 32_000, n_valid: int = 2_000, n_test: int | None = None,
                n_ood: int = 2_000, knobs: dict | None = None, ood_knobs: dict | None = None,
                base_seed: int = 0, strata: Sequence[int] | None = None) -> Suite:
    """Generate and deduplicate every split of a task.

    The test size defaults to the task's `N_TEST`, and the OOD split uses the task's
    `OOD_KNOBS` on top of `knobs`. `strata` replaces the task's in-distribution strata
    (T1's calibration knob P); the OOD strata stay the task's. Duplicates (by `exact_key`) are dropped within each split
    and from every split against all splits before it (train, valid, test, ood), then the
    split is topped up from the same generator stream, so the sizes are exact.
    """
    n_test = n_test if n_test is not None else task.N_TEST
    knobs = knobs or {}
    ood_knobs = {**knobs, **task.OOD_KNOBS, **(ood_knobs or {})}
    strata = tuple(strata) if strata else task.strata
    plan = {"train": (n_train, strata, knobs), "valid": (n_valid, strata, knobs),
            "test": (n_test, strata, knobs), "ood": (n_ood, task.ood_strata, ood_knobs)}
    seen: set[tuple] = set()
    splits, removed = {}, {}
    for split, (n, strata, kn) in plan.items():
        rng = random.Random(split_seed(task, split, base_seed))
        out, dropped, i = [], 0, 0
        while len(out) < n:
            p = task.generate(rng, strata[i % len(strata)], **kn)
            i += 1
            if task.solve(p) != p.answer:
                raise AssertionError(f"{task.name}/{split}: the solver disagrees with the generator")
            key = exact_key(p)
            if key in seen:
                dropped += 1
                i -= 1                     # keep the round-robin over strata balanced
                continue
            seen.add(key)
            out.append(p)
        splits[split], removed[split] = out, dropped
    return Suite(task.name, splits, removed)


def fresh_train(task: Task, n: int, epoch: int, *, knobs: dict | None = None, strata: Sequence[int] | None = None,
                exclude: frozenset | set = frozenset(), base_seed: int = 0) -> list[Problem]:
    """`n` new training problems for one epoch (`data.fresh_each_epoch`, a diagnostic of
    2026-12-17: unlimited data, so nothing can be memorised). They come from the training
    generator's stream for that epoch, round-robin over the strata, deduplicated within the
    epoch and against `exclude` (the exact keys of the evaluation splits). A pure function
    of its arguments, so a resumed run sees the same problems."""
    rng = random.Random(f"{split_seed(task, 'train', base_seed)}:fresh:{epoch}")
    strata = tuple(strata) if strata else task.strata
    out: list[Problem] = []
    seen: set[tuple] = set()
    while len(out) < n:
        p = task.generate(rng, strata[len(out) % len(strata)], **(knobs or {}))
        if task.solve(p) != p.answer:
            raise AssertionError(f"{task.name}/fresh: the solver disagrees with the generator")
        key = exact_key(p)
        if key in seen or key in exclude:
            continue
        seen.add(key)
        out.append(p)
    return out


def fingerprint(suite: Suite) -> str:
    """SHA-1 (first 12 hex digits) of every problem of every split, in order: the hash that
    is recorded when the generators are frozen, and logged with every run."""
    digest = hashlib.sha1()
    for split in SPLITS:
        for p in suite.splits[split]:
            digest.update(repr((p.facts, p.query, p.candidates, p.answer, p.stratum)).encode())
    return digest.hexdigest()[:12]


def by_stratum(problems: Iterable[Problem]) -> dict[int, list[Problem]]:
    """Problems grouped by stratum, in sorted stratum order."""
    groups: dict[int, list[Problem]] = {}
    for p in problems:
        groups.setdefault(p.stratum, []).append(p)
    return dict(sorted(groups.items()))


def mean_over(problems: Sequence[Problem], value: Callable[[Problem], float]) -> float:
    return sum(value(p) for p in problems) / len(problems)
