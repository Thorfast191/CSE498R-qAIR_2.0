"""T3, elimination: the main Stage B task (CLAUDE.md section 7, predictions P1-P5).
Version 2 (2026-12-16), after version 1 (qair.tasks.elimination_v1) failed the audit.

Roles in one problem (symbols drawn at random per problem):
  - the queried entity e and 2 distractor entities;
  - K = 8 candidates, each with exactly one FITS fact and one EXCLUDES fact;
  - one property per evidence fact ("p FITS c" or "p EXCLUDES c"), each held by exactly
    one entity ("x HAS p"). A property held by e is a held property.
A candidate's status depends on who holds the properties behind its two facts:

  status            FITS property held by   EXCLUDES property held by   evidence
  answer (1)        e                       a distractor entity         supported
  decoy (d)         e                       e                           supported, then cancelled
  excluded-only (2) a distractor entity     e                           against
  unsupported       a distractor entity     a distractor entity         none   (K - 3 - d)

The answer is the only candidate supported by a held property and excluded by none (the
solver checks this). Dose d ∈ {0, 1, 2, 3}; the number of facts (4K = 32) and of candidates
is the same at every d. OOD (descriptive): K = 10, d ∈ {0, ..., 5}.

Why this layout (each point is a shortcut version 1 had or could have had):
  - every candidate has one FITS and one EXCLUDES fact: mention counts carry no signal;
  - every property carries one evidence fact: property statistics carry no signal;
  - excluded-only stays at 2: "exactly one fact from a held property" (which ignores
    FITS vs EXCLUDES) picks among the answer and the 2 excluded-only candidates, 1/3 at
    every d, instead of solving the top dose;
  - unsupported ≥ 2: "not excluded by a held property" stays ≤ 1/3.
Distractor properties get a random distractor holder (each distractor entity holds at
least one), so "the two properties have different holders" is also at most 1/3.

`n_extra` (the calibration knob, default 0): extra irrelevant (property, fact) pairs about
non-candidate symbols, half held by e and half by distractor entities.
"""
from __future__ import annotations

import random

from qair.tasks.core import N_SYMBOLS, Problem

name = "t3"
version = 2
strata = (0, 1, 2, 3)
ood_strata = (0, 1, 2, 3, 4, 5)
OOD_KNOBS = {"n_candidates": 10}
N_TEST = 10_000
N_CANDIDATES = 8
N_EXCLUDED_ONLY = 2
N_DISTRACTOR_ENTITIES = 2
HOLDERS = {"answer": (True, False), "decoy": (True, True),        # (FITS property held by e,
           "excluded-only": (False, True), "unsupported": (False, False)}   # EXCLUDES property held by e)


def generate(rng: random.Random, stratum: int, n_candidates: int = N_CANDIDATES,
             n_excluded_only: int = N_EXCLUDED_ONLY, n_extra: int = 0) -> Problem:
    """One T3 problem with d = `stratum` decoys."""
    d, k = stratum, n_candidates
    n_unsupported = k - 1 - d - n_excluded_only
    if d < 0 or n_unsupported < 2:
        raise ValueError(f"d = {d} leaves {n_unsupported} unsupported candidates for K = {k} (need >= 2)")
    if n_extra % 2:
        raise ValueError("n_extra must be even (half held by e, half by distractor entities)")
    n_props = 2 * k + n_extra
    n_symbols = 1 + N_DISTRACTOR_ENTITIES + n_props + k + n_extra
    if n_symbols > N_SYMBOLS:
        raise ValueError(f"needs {n_symbols} symbols, the pool has {N_SYMBOLS}")
    pool = rng.sample(range(N_SYMBOLS), n_symbols)
    e, dist = pool[0], pool[1:1 + N_DISTRACTOR_ENTITIES]
    props = pool[1 + N_DISTRACTOR_ENTITIES:1 + N_DISTRACTOR_ENTITIES + n_props]
    cands = pool[1 + N_DISTRACTOR_ENTITIES + n_props:1 + N_DISTRACTOR_ENTITIES + n_props + k]
    fresh = pool[1 + N_DISTRACTOR_ENTITIES + n_props + k:]

    status = ["answer"] + ["decoy"] * d + ["excluded-only"] * n_excluded_only + ["unsupported"] * n_unsupported
    evidence = []                                   # (held by e?, relation, object)
    for c, s in zip(cands, status):
        fits_held, excl_held = HOLDERS[s]
        evidence += [(fits_held, "FITS", c), (excl_held, "EXCLUDES", c)]
    evidence += [(i < n_extra // 2, rng.choice(("FITS", "EXCLUDES")), fresh[i]) for i in range(n_extra)]

    n_dist = sum(not held for held, _, _ in evidence)
    holders = list(dist) + [rng.choice(dist) for _ in range(n_dist - len(dist))]   # each holds >= 1
    rng.shuffle(holders)
    facts = []
    for prop, (held, relation, obj) in zip(props, evidence):
        facts.append((e if held else holders.pop(), "HAS", prop))
        facts.append((prop, relation, obj))

    rng.shuffle(facts)
    order = list(range(k))
    rng.shuffle(order)
    return Problem(task=name, facts=tuple(facts), query=e, candidates=tuple(cands[i] for i in order),
                   answer=cands[0], stratum=d, status=tuple(status[i] for i in order))


# --------------------------------------------------------------------------------------
# Solver and reference rules
# --------------------------------------------------------------------------------------
def holder_of(p: Problem) -> dict[int, int]:
    return {o: s for s, r, o in p.facts if r == "HAS"}


def held_properties(p: Problem) -> set[int]:
    return {prop for prop, holder in holder_of(p).items() if holder == p.query}


def candidate_facts(p: Problem, c: int) -> dict[str, int]:
    """The property behind each of a candidate's facts: {"FITS": p1, "EXCLUDES": p2}."""
    return {r: s for s, r, o in p.facts if o == c and r != "HAS"}


def evidence(p: Problem) -> dict[int, tuple[bool, bool]]:
    """Per candidate: (supported by a held property, excluded by a held property)."""
    held = held_properties(p)
    return {c: (any(s in held and r == "FITS" and o == c for s, r, o in p.facts),
                any(s in held and r == "EXCLUDES" and o == c for s, r, o in p.facts)) for c in p.candidates}


def solve(p: Problem) -> int:
    """The only candidate supported by a held property and excluded by none."""
    winners = [c for c, (sup, exc) in evidence(p).items() if sup and not exc]
    if len(winners) != 1:
        raise AssertionError(f"{len(winners)} candidates are supported and not excluded")
    return winners[0]


def heuristics(p: Problem) -> dict[str, float]:
    """Expected accuracy of each rule that skips part of the reasoning (ties split evenly)."""
    k = len(p.candidates)
    ev = evidence(p)
    held, holder = held_properties(p), holder_of(p)
    facts_of = {c: candidate_facts(p, c) for c in p.candidates}
    fits = {c: sum(r == "FITS" and o == c for _, r, o in p.facts) for c in p.candidates}
    excl = {c: sum(r == "EXCLUDES" and o == c for _, r, o in p.facts) for c in p.candidates}
    last = {c: max(i for i, (_, _, o) in enumerate(p.facts) if o == c) for c in p.candidates}
    blind = [c for c in p.candidates if fits[c] > 0 and excl[c] == 0]
    one_held = [c for c in p.candidates if sum(q in held for q in facts_of[c].values()) == 1]
    split = [c for c in p.candidates if len({holder[q] for q in facts_of[c].values()}) == 2]
    return {
        "random": 1 / k,
        "positive only": _pick(p.answer, [c for c, (s, _) in ev.items() if s]),
        "negative only": _pick(p.answer, [c for c, (_, x) in ev.items() if not x]),
        "net mentions": _argmax_share({c: fits[c] - excl[c] for c in p.candidates}, p.answer),
        "mentioned last": _argmax_share(last, p.answer),
        "ignore holders": _pick(p.answer, blind) if blind else 1 / k,
        "held-fact count (relation-blind)": _pick(p.answer, one_held),
        "different holders (query-blind)": _pick(p.answer, split),
    }


def floors(stratum: int, n_candidates: int = N_CANDIDATES, n_excluded_only: int = N_EXCLUDED_ONLY,
           **_: object) -> dict[str, float]:
    """The designed expected accuracy of each rule at dose d = `stratum`. For "different
    holders" (it depends on the random holders) this is an upper bound, checked as one."""
    k, d = n_candidates, stratum
    return {"random": 1 / k, "positive only": 1 / (1 + d), "negative only": 1 / (k - d - n_excluded_only),
            "net mentions": 1 / k, "mentioned last": 1 / k, "ignore holders": 1 / k,
            "held-fact count (relation-blind)": 1 / (1 + n_excluded_only),
            "different holders (query-blind)": 1 / (1 + n_excluded_only)}


UPPER_BOUNDS = ("different holders (query-blind)",)


def surface_features(p: Problem) -> list[list[float]]:
    """Per candidate, features that need no reasoning about holders: its FITS and EXCLUDES
    mentions, the mean and last position of its mentions, its position in the candidate
    list, and for the property behind each of its two facts: how many facts mention that
    property, and the share of FITS among that property's evidence facts."""
    n = len(p.facts)
    out_facts: dict[int, list[str]] = {}
    for s, r, _ in p.facts:
        if r != "HAS":
            out_facts.setdefault(s, []).append(r)

    def prop_stats(prop: int | None) -> list[float]:
        rels = out_facts.get(prop, []) if prop is not None else []
        return [len(rels) + 1.0, sum(r == "FITS" for r in rels) / max(len(rels), 1)]

    rows = []
    for j, c in enumerate(p.candidates):
        where = [i for i, (_, _, o) in enumerate(p.facts) if o == c]
        f = candidate_facts(p, c)
        rows.append([sum(r == "FITS" and o == c for _, r, o in p.facts),
                     sum(r == "EXCLUDES" and o == c for _, r, o in p.facts),
                     sum(where) / len(where) / n, max(where) / n, j / len(p.candidates),
                     *prop_stats(f.get("FITS")), *prop_stats(f.get("EXCLUDES"))])
    return rows


def _pick(answer: int, among: list[int]) -> float:
    return (answer in among) / len(among) if among else 0.0


def _argmax_share(score: dict[int, float], answer: int) -> float:
    best = max(score.values())
    return _pick(answer, [c for c, v in score.items() if v == best])
