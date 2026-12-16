"""T3 version 1, as pre-registered on 2026-12-16. FAILED the shortcut audit; NOT USED.

Kept only so that the audit result reported in CLAUDE.md section 12 can be reproduced
(`python -m qair.tasks.audit t3v1`). The task used in Stage B is qair.tasks.elimination
(version 2). The two problems found:
  - surface leak: several evidence facts share a property, and a pair of facts on the same
    side must use two different properties, so the property statistics behind a
    candidate's facts depend on its status (a logistic regression on surface features
    scores 36%, chance 16.7%; 23% even with `balance`);
  - counting rule: the number of a candidate's facts that come from a held property is 1
    for the answer, 2 for a decoy, 0 for an unsupported candidate and 1 for an
    excluded-only one, so "exactly one held fact" scores 1/(4 - d): 100% at d = 3, without
    telling FITS from EXCLUDES.

Original description:

Roles in one problem (symbols drawn at random per problem):
  - the queried entity e and 2 distractor entities;
  - 3 held properties (e HAS p) and 3 distractor properties, each held by one distractor
    entity, so every property has exactly one holder;
  - K = 6 candidates, each with exactly one FITS fact and one EXCLUDES fact.
A candidate's status depends on which properties its two facts come from:

  status          FITS from              EXCLUDES from          evidence
  answer          a held property        a distractor property  supported
  decoy (d)       a held property        another held property  supported, then cancelled
  unsupported (U) a distractor property  a distractor property  none
  excluded-only   a distractor property  a held property        against   (K - 1 - d - U)

The answer is the only candidate supported by a held property and excluded by none (the
solver checks this). Dose d ∈ {0, 1, 2, 3} with U = 2; OOD: K = 8, d ∈ {0, ..., 5}.

`balance` (an option, off as pre-registered): the facts carried by held and distractor
properties differ with d in number and in FITS/EXCLUDES mix (held: 1 + d FITS and
K - 1 - U EXCLUDES; distractor: K - 1 - d FITS and 1 + U EXCLUDES), which a model could
use to tell held from distractor properties without reading who holds them. With
`balance=True`, filler facts about non-candidate symbols ("p FITS x", "p EXCLUDES x")
bring both sides to the same FITS and EXCLUDES totals at every d (K - 1 and
max(K - 1 - U, 1 + U)) and every property to the same load pattern, so the number of facts
is fixed (22 at K = 6) and property-level counts carry no signal. The shortcut audit
(qair.tasks.audit) decides between the two.

`n_extra` (the pre-registered calibration knob, default 0): extra irrelevant facts about
non-candidate symbols, half from held and half from distractor properties.
"""
from __future__ import annotations

import random

from qair.tasks.core import N_SYMBOLS, Problem

name = "t3v1"
version = 1
strata = (0, 1, 2, 3)
ood_strata = (0, 1, 2, 3, 4, 5)
OOD_KNOBS = {"n_candidates": 8}
N_TEST = 10_000
N_CANDIDATES = 6
N_UNSUPPORTED = 2
N_HELD = 3
N_DISTRACTOR_PROPS = 3
N_DISTRACTOR_ENTITIES = 2


def targets(n_candidates: int, n_unsupported: int) -> tuple[int, int]:
    """FITS and EXCLUDES totals per side (held, distractor) with `balance`: the largest
    each side needs at any dose d in 0 .. K - 1 - U, so the length is the same at every d."""
    return n_candidates - 1, max(n_candidates - 1 - n_unsupported, 1 + n_unsupported)


def generate(rng: random.Random, stratum: int, n_candidates: int = N_CANDIDATES,
             n_unsupported: int = N_UNSUPPORTED, balance: bool = False, n_extra: int = 0) -> Problem:
    """One T3 problem with d = `stratum` decoys."""
    d, k, u = stratum, n_candidates, n_unsupported
    n_excl_only = k - 1 - d - u
    if d < 0 or n_excl_only < 0:
        raise ValueError(f"d = {d} is outside 0 .. {k - 1 - u} for K = {k}, U = {u}")
    if n_extra % 2:
        raise ValueError("n_extra must be even (half held, half distractor)")
    t_fits, t_excl = targets(k, u)
    n_fillers = 2 * (t_fits + t_excl) - 2 * k if balance else 0
    n_symbols = 1 + N_DISTRACTOR_ENTITIES + N_HELD + N_DISTRACTOR_PROPS + k + n_fillers + n_extra
    if n_symbols > N_SYMBOLS:
        raise ValueError(f"needs {n_symbols} symbols, the pool has {N_SYMBOLS}")
    pool = rng.sample(range(N_SYMBOLS), n_symbols)
    take = lambda n: [pool.pop() for _ in range(n)]  # noqa: E731
    e, dist_entities = take(1)[0], take(N_DISTRACTOR_ENTITIES)
    held, dprops = take(N_HELD), take(N_DISTRACTOR_PROPS)
    cands, fresh = take(k), take(n_fillers + n_extra)

    facts = [(e, "HAS", p) for p in held]
    holders = list(dist_entities) + [rng.choice(dist_entities) for _ in range(N_DISTRACTOR_PROPS - N_DISTRACTOR_ENTITIES)]
    rng.shuffle(holders)
    facts += [(h, "HAS", p) for h, p in zip(holders, dprops)]

    status = ["answer"] + ["decoy"] * d + ["unsupported"] * u + ["excluded-only"] * n_excl_only
    # Evidence slots per side: (relation, candidate, pair id or None); a pair's two facts
    # must come from two different properties of that side.
    held_side, dist_side = [], []
    for c, s in zip(cands, status):
        if s == "answer":
            held_side.append(("FITS", c, None)); dist_side.append(("EXCLUDES", c, None))
        elif s == "decoy":
            held_side += [("FITS", c, c), ("EXCLUDES", c, c)]
        elif s == "unsupported":
            dist_side += [("FITS", c, c), ("EXCLUDES", c, c)]
        else:
            dist_side.append(("FITS", c, None)); held_side.append(("EXCLUDES", c, None))

    for side, props in ((held_side, held), (dist_side, dprops)):
        if balance:
            fits_fill = t_fits - sum(r == "FITS" for r, _, _ in side)
            excl_fill = t_excl - sum(r == "EXCLUDES" for r, _, _ in side)
            side_fill = ["FITS"] * fits_fill + ["EXCLUDES"] * excl_fill
            capacity = _even_split(t_fits + t_excl, len(props), rng)
        else:
            side_fill, capacity = [], None
        facts += _assign(side, side_fill, props, capacity, fresh, rng)
    for i in range(n_extra):                        # the calibration knob: irrelevant facts
        props = held if i < n_extra // 2 else dprops
        facts.append((rng.choice(props), rng.choice(("FITS", "EXCLUDES")), fresh.pop()))

    rng.shuffle(facts)
    order = list(range(k))
    rng.shuffle(order)
    return Problem(task=name, facts=tuple(facts), query=e, candidates=tuple(cands[i] for i in order),
                   answer=cands[0], stratum=d, status=tuple(status[i] for i in order))


def _even_split(total: int, n: int, rng: random.Random) -> list[int]:
    loads = [total // n + (i < total % n) for i in range(n)]
    rng.shuffle(loads)
    return loads


def _assign(slots: list, fillers: list[str], props: list[int], capacity: list[int] | None,
            fresh: list[int], rng: random.Random, tries: int = 1000) -> list:
    """Give each evidence slot a property (the two slots of a pair get different ones),
    within each property's capacity if given, then fill the remaining capacity with filler
    facts about fresh symbols. Random, with restarts when the capacities cannot be met."""
    for _ in range(tries):
        left = list(capacity) if capacity else [len(slots)] * len(props)
        used: dict[int, int] = {}
        facts, ok = [], True
        for rel, c, pair in rng.sample(slots, len(slots)):
            choices = [i for i in range(len(props)) if left[i] > 0 and used.get(pair) != i]
            if not choices:
                ok = False
                break
            i = rng.choice(choices)
            left[i] -= 1
            if pair is not None:
                used[pair] = i
            facts.append((props[i], rel, c))
        if not ok:
            continue
        slots_left = [i for i in range(len(props)) for _ in range(left[i])] if capacity else []
        if len(slots_left) != len(fillers):
            raise AssertionError("filler count does not match the remaining capacity")
        rng.shuffle(slots_left)
        facts += [(props[i], rel, fresh.pop()) for i, rel in zip(slots_left, fillers)]
        return facts
    raise RuntimeError("could not assign evidence within the property capacities")


def held_properties(p: Problem) -> set[int]:
    return {o for s, r, o in p.facts if s == p.query and r == "HAS"}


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
    ev = evidence(p)
    k = len(p.candidates)
    supported = [c for c, (s, _) in ev.items() if s]
    not_excluded = [c for c, (_, x) in ev.items() if not x]
    fits = {c: sum(r == "FITS" and o == c for _, r, o in p.facts) for c in p.candidates}
    excl = {c: sum(r == "EXCLUDES" and o == c for _, r, o in p.facts) for c in p.candidates}
    net = {c: fits[c] - excl[c] for c in p.candidates}
    last = {c: max(i for i, (_, _, o) in enumerate(p.facts) if o == c) for c in p.candidates}
    # Ignoring who holds a property: supported by some property and excluded by none.
    blind = [c for c in p.candidates if fits[c] > 0 and excl[c] == 0]
    return {
        "random": 1 / k,
        "positive only": (p.answer in supported) / len(supported),
        "negative only": (p.answer in not_excluded) / len(not_excluded),
        "net mentions": _argmax_share(net, p.answer),
        "mentioned last": _argmax_share(last, p.answer),
        "ignore holders": (p.answer in blind) / len(blind) if blind else 1 / k,
        "held-fact count (relation-blind)": _count_rule(p),
    }


def _count_rule(p: Problem) -> float:
    """Pick among the candidates with exactly one fact from a held property."""
    held = held_properties(p)
    ones = [c for c in p.candidates if sum(s in held and o == c for s, r, o in p.facts if r != "HAS") == 1]
    return (p.answer in ones) / len(ones)


def floors(stratum: int, n_candidates: int = N_CANDIDATES, n_unsupported: int = N_UNSUPPORTED,
           **_: object) -> dict[str, float]:
    """The designed expected accuracy of each heuristic at dose d = `stratum`."""
    k = n_candidates
    return {"random": 1 / k, "positive only": 1 / (1 + stratum), "negative only": 1 / (1 + n_unsupported),
            "net mentions": 1 / k, "mentioned last": 1 / k, "ignore holders": 1 / k,
            "held-fact count (relation-blind)": 1 / (k - stratum - n_unsupported)}


def surface_features(p: Problem) -> list[list[float]]:
    """Per candidate, features that need no reasoning about holders: its FITS and EXCLUDES
    mentions, the mean and last position of its mentions, its position in the candidate
    list, and for the property behind its FITS fact and behind its EXCLUDES fact: how many
    facts mention that property, and the share of FITS among that property's facts."""
    n = len(p.facts)
    mentions: dict[int, list[tuple[str, int]]] = {}
    for s, r, o in p.facts:
        if r != "HAS":
            mentions.setdefault(s, []).append((r, o))

    def prop_stats(prop: int | None) -> list[float]:
        if prop is None:
            return [0.0, 0.0]
        out = mentions.get(prop, [])
        return [len(out) + 1.0, sum(r == "FITS" for r, _ in out) / max(len(out), 1)]   # +1: its HAS fact

    rows = []
    for j, c in enumerate(p.candidates):
        where = [i for i, (_, _, o) in enumerate(p.facts) if o == c]
        fits_prop = next((s for s, r, o in p.facts if r == "FITS" and o == c), None)
        excl_prop = next((s for s, r, o in p.facts if r == "EXCLUDES" and o == c), None)
        rows.append([sum(r == "FITS" and o == c for _, r, o in p.facts),
                     sum(r == "EXCLUDES" and o == c for _, r, o in p.facts),
                     sum(where) / len(where) / n, max(where) / n, j / len(p.candidates),
                     *prop_stats(fits_prop), *prop_stats(excl_prop)])
    return rows


def _argmax_share(score: dict[int, float], answer: int) -> float:
    best = max(score.values())
    winners = [c for c, v in score.items() if v == best]
    return (answer in winners) / len(winners)
