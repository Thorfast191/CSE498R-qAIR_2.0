"""Symbolic graph encoding of ProsQA, after Zhu et al. (2025) (CLAUDE.md §5).

Reference: the official code of "Reasoning by Superposition" (Zhu et al., 2025),
github.com/Ber666/reasoning-by-superposition (`dataset.py`, `stokenizer.py`; read at commit
72d22af). This module is our own implementation of the same encoding, built from the graph
stored in our cache (`idx_to_symbol`, `edges`, `root`, `target`, `neg_target`), so it needs
none of their files. Their data files hold exactly our 3-4-hop problems, and our shortest-
path layers reproduce their `neighbor_k` field on every problem (checked once, 2026-12-11).

Layout (one token per item):

    prompt:  <bos> u v | u v | ... | u v [Q] c1 c2 [R] root
    no_cot:  prompt <ans> t <eos>
    cot:     prompt <cot> n1 n2 ... nD </cot> <ans> t <eos>

`u v` is an edge ("u is a v"), c1 c2 are the two candidates, `t` is the answer (target)
and n1 ... nD is a shortest path from the root to the target (nD = t; D = number of hops).
Every node is written as a node token "0" ... "30": by default its index in
`idx_to_symbol` (ProsQA's own numbering, which follows the graph's order), or, with
`relabel`, a random distinct id.

Differences from the reference layout (recorded in CLAUDE.md §7):
  - `<bos>` where they start with `<eos>`, and `<ans>` for their `[A]`;
  - the chain is wrapped in `<cot> ... </cot>` (they have no markers), so the section 5
    evaluation protocol (generate until `</cot>`, count forced endings) is the same in both
    input formats.

Randomness: the edge order, the candidate order and the chain-of-thought path come from a
`random.Random` passed in by the caller (see `layout_rng`), so a layout is a pure function
of its seed string. The reference re-draws them every epoch; we do the same in training when
`data.reshuffle_each_epoch` is set, and use one fixed layout per example otherwise.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Sequence

from qair.data.tokenizer import SPECIAL_TOKENS, WordTokenizer

MAX_NODES = 31                       # node tokens "0".."30", as in the reference (ProsQA: <= 28)
NODE_TOKENS: tuple[str, ...] = tuple(str(i) for i in range(MAX_NODES))
EDGE_SEP, QUESTION, ROOT = "|", "[Q]", "[R]"


def symbolic_vocab() -> list[str]:
    """The fixed symbolic vocabulary: our special tokens, the node tokens and 3 markers.

    It does not depend on any data split, so nothing can leak through it."""
    return [*SPECIAL_TOKENS, *NODE_TOKENS, EDGE_SEP, QUESTION, ROOT]


def symbolic_tokenizer() -> WordTokenizer:
    return WordTokenizer(symbolic_vocab())


def layout_rng(idx: int, seed: int | None = None, epoch: int | None = None) -> random.Random:
    """The random source of one example's layout.

    With `epoch=None`: the fixed layout of example `idx` (the same for every run, seed and
    model; used for evaluation, and for training without reshuffling). Otherwise: the
    training layout of (seed, epoch, idx). String seeds are hashed with SHA-512 by `random`,
    so this is deterministic across processes and Python runs.
    """
    key = f"fixed:{idx}" if epoch is None else f"train:{seed}:{epoch}:{idx}"
    return random.Random(key)


def shortest_path_layers(edges: Sequence[Sequence[int]], root: int, target: int) -> list[list[int]]:
    """Nodes on some shortest root -> target path, by depth: layer 0 is [root], the last
    layer is [target]. (The reference stores this as `neighbor_k`.)

    Raises:
        ValueError: if the target is not reachable from the root.
    """
    children: dict[int, list[int]] = {}
    parents: dict[int, list[int]] = {}
    for u, v in edges:
        children.setdefault(u, []).append(v)
        parents.setdefault(v, []).append(u)
    from_root, to_target = _bfs(children, root), _bfs(parents, target)
    if target not in from_root:
        raise ValueError(f"target {target} is not reachable from root {root}")
    depth = from_root[target]
    layers: list[list[int]] = [[] for _ in range(depth + 1)]
    for node, d in from_root.items():
        if node in to_target and d + to_target[node] == depth:
            layers[d].append(node)
    return [sorted(layer) for layer in layers]


def _bfs(adjacency: dict[int, list[int]], start: int) -> dict[int, int]:
    dist, queue = {start: 0}, deque([start])
    while queue:
        u = queue.popleft()
        for v in adjacency.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def sample_path(edges: Sequence[Sequence[int]], layers: list[list[int]], rng: random.Random) -> list[int]:
    """A shortest root -> target path n1 ... nD (root excluded): at each depth, a uniform
    choice among the next layer's nodes that are children of the current node (the same
    procedure as the reference's chain-of-thought sampling)."""
    edge_set = {(u, v) for u, v in edges}
    path, current = [], layers[0][0]
    for layer in layers[1:]:
        current = rng.choice([v for v in layer if (current, v) in edge_set])
        path.append(current)
    return path


@dataclass(frozen=True)
class SymbolicExample:
    """One problem in the symbolic layout (token ids), plus what evaluation needs."""

    seq: list[int]          # <bos> ... <eos>
    prompt_len: int         # len(<bos> edges [Q] c1 c2 [R] root)
    concept_pos: int        # index in `seq` of the answer token t
    options: list[int]      # the candidates' token ids, in prompt order
    label: int              # which option is the answer (0 or 1)
    answer: list[int]       # the tokens between <ans> and <eos>: [t]
    node_ids: list[int]     # node index -> its id number (identity unless relabelled)


def encode_symbolic(record: dict, fmt: str, tok: WordTokenizer, layers: list[list[int]],
                    rng: random.Random, shuffle_candidates: bool, relabel: bool) -> SymbolicExample:
    """Lay out one cached record in the symbolic encoding.

    Args:
        record: a cached ProsQA record (uses `graph` and `label`).
        fmt: "no_cot" or "cot" (target format).
        layers: `shortest_path_layers` of the record's graph (computed once per record).
        rng: the layout's random source (`layout_rng`). Draw order: edge order, node ids,
            candidate order, chain-of-thought path.
        shuffle_candidates: draw the candidate order at random (training with reshuffling);
            otherwise keep the order of the original question, as stored in the cache.
        relabel: give the nodes random distinct ids in 0..30 instead of their index.
    """
    g = record["graph"]
    n_nodes, edges = len(g["idx_to_symbol"]), [tuple(e) for e in g["edges"]]
    if n_nodes > MAX_NODES:
        raise ValueError(f"record {record['idx']}: {n_nodes} nodes, the symbolic vocab has {MAX_NODES}")
    order = list(range(len(edges)))
    rng.shuffle(order)
    node_ids = rng.sample(range(MAX_NODES), n_nodes) if relabel else list(range(n_nodes))
    node = lambda v: tok.stoi[NODE_TOKENS[node_ids[v]]]  # noqa: E731
    target, neg = g["target"], g["neg_target"]
    candidates = [target, neg] if record["label"] == 0 else [neg, target]   # question order
    if shuffle_candidates and rng.random() < 0.5:
        candidates.reverse()

    prompt = [tok.bos_id]
    for k, e in enumerate(order):
        u, v = edges[e]
        prompt += ([tok.stoi[EDGE_SEP]] if k else []) + [node(u), node(v)]
    prompt += [tok.stoi[QUESTION], node(candidates[0]), node(candidates[1]), tok.stoi[ROOT], node(g["root"])]
    if fmt == "no_cot":
        before_answer = [tok.ans_id]
    elif fmt == "cot":
        path = sample_path(edges, layers, rng)
        before_answer = [tok.cot_id, *(node(v) for v in path), tok.end_cot_id, tok.ans_id]
    else:
        raise ValueError(f"unknown format {fmt!r}")
    answer = [node(target)]
    seq = [*prompt, *before_answer, *answer, tok.eos_id]
    return SymbolicExample(seq=seq, prompt_len=len(prompt), concept_pos=len(prompt) + len(before_answer),
                           options=[node(c) for c in candidates], label=candidates.index(target),
                           answer=answer, node_ids=node_ids)


def parse_symbolic(tokens: Sequence[str]) -> dict:
    """Read a symbolic sequence (token strings) back into its parts, for tests and debugging.

    Returns a dict with `edges` (set of (u, v) id pairs), `n_edges` (edges listed, counting
    repeats), `candidates` [c1, c2], `root`, `path` (ids between <cot> and </cot>, empty for
    no_cot) and `answer` (the id after <ans>), all as node id numbers.
    """
    tokens = list(tokens)
    if tokens[0] != "<bos>":
        raise ValueError("a symbolic sequence starts with <bos>")
    q, r = tokens.index(QUESTION), tokens.index(ROOT)
    edge_tokens = [t for t in tokens[1:q] if t != EDGE_SEP]
    if len(edge_tokens) % 2 or tokens[1:q].count(EDGE_SEP) != len(edge_tokens) // 2 - 1:
        raise ValueError("malformed edge list")
    edges = {(int(a), int(b)) for a, b in zip(edge_tokens[::2], edge_tokens[1::2])}
    path = []
    if "<cot>" in tokens:
        path = [int(t) for t in tokens[tokens.index("<cot>") + 1: tokens.index("</cot>")]]
    answer = int(tokens[tokens.index("<ans>") + 1])
    return {"edges": edges, "n_edges": len(edge_tokens) // 2, "candidates": [int(tokens[q + 1]), int(tokens[q + 2])],
            "root": int(tokens[r + 1]), "path": path, "answer": answer}
