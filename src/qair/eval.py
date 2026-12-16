"""Evaluation: restricted two-candidate collapse, the same for every model (CLAUDE.md §5).

Reported accuracy
    At the answer's concept-token position, the model's probabilities are renormalised over
    the two candidate tokens {target, neg_target}; the larger one is the prediction. Models
    return log-probabilities, so this is a log-softmax over the two gathered values; for the
    Born-rule head (Phase 3) that is exactly the Born rule restricted to the two outcomes.

Protocol
    no_cot: the input is `<bos> question <ans>`, then the prefix `<entity> is a` is forced
        and the collapse is read at the concept position. Because the model is causal, this
        equals one teacher-forced pass over the gold sequence read at `concept_index`
        (the tokens after the concept cannot influence it); `tests/test_eval.py` checks this.
    cot: `<cot>` is forced as the first generated token, then the model generates greedily
        until it emits `</cot>`. If it emits `<ans>` or `<eos>` first, or reaches
        `max_cot_tokens` generated tokens (fewer if the sequence would exceed `max_len`),
        `</cot>` is forced instead and the example counts as a forced ending. Then
        `<ans> <entity> is a` is forced and the same collapse is read.

Secondary metrics
    exact_match: would greedy decoding after `<ans>` reproduce the whole gold answer and
        `<eos>`? Computed with teacher forcing: greedy decoding reproduces the gold answer
        exactly when the argmax equals the gold token at every answer position.
    nll2: mean -log p(gold) under the two-candidate distribution.
    lm_loss: mean next-token NLL over the supervised tokens of the gold sequences (the same
        loss as training); it breaks validation-accuracy ties.
    by_steps / by_nodes / by_edges: accuracy and exact match per difficulty bucket.
    shots (eval only): k samples from the two-candidate distribution, majority vote, a
        seeded coin for ties; accuracy as mean ± sample std over `shot_repeats` repeats.

Rule-based reference (every block)
    "Fewer parents": pick the candidate with fewer incoming edges in the problem's graph
    (a tie counts as half right). It needs no reasoning, yet scores about 65% on 3-4-hop
    test problems and 72% on 5-6-hop ones, so chance (50%) is not the right floor.
    rule_acc: the rule's accuracy on the block (model independent).
    acc_rule_wrong: the model's accuracy on the problems where the rule picks the wrong
        candidate (n_rule_wrong of them). A HEADLINE metric: a model that only counts
        parents scores 0 there, so it isolates reasoning from this shortcut.
    acc_rule_tie: accuracy where both candidates have as many parents (n_rule_tie), so the
        rule gives no signal; acc_rule_not_right: wrong or tied (n_rule_not_right), the
        larger shortcut-free subset. Secondary metrics (decided 2026-12-12).

Hop blocks
    With `data.train_hops` set (e.g. 3-4), valid and test are each reported as two blocks:
    `<split>` holds the hops the model was trained on (in-distribution: model selection
    and the headline number) and `<split>_ood` the other evaluated hops (e.g. 5-6), a
    length-generalisation test. Each block's metrics name its hops.

Usage:
    python -m qair.eval configs/experiments/B1.yaml [key=value ...] [eval.split=test]
evaluates the run's best.pt on one split (both of its blocks) and writes
predictions_<block>.csv.
"""
from __future__ import annotations

import contextlib
import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
from torch import nn

from qair.data.dataset import IGNORE_INDEX, ProsQADataset, collate
from qair.data.tokenizer import WordTokenizer

# Graph-size buckets: roughly terciles of the test split (nodes 14-28: 119/191/190 problems;
# edges 16-54: 183/166/151). Fixed constants, so every run uses the same buckets.
NODE_BINS = ((None, 21), (22, 23), (24, None))
EDGE_BINS = ((None, 33), (34, 38), (39, None))
PREDICTION_FIELDS = ("idx", "n_steps", "n_nodes", "n_edges", "option_0", "option_1", "label",
                     "pred", "correct", "p_gold", "exact_match", "forced_end", "cot_tokens",
                     "parents_target", "parents_neg", "rule_correct", "cot")


@dataclass
class EvalResult:
    """Metrics of one evaluation, plus one row per example for the predictions CSV."""

    metrics: dict[str, Any]
    rows: list[dict[str, Any]] = field(repr=False)


# --------------------------------------------------------------------------------------
# Building blocks (model independent)
# --------------------------------------------------------------------------------------
def restricted_collapse(logp: torch.Tensor, options: torch.Tensor) -> torch.Tensor:
    """Log-probabilities renormalised over the candidates (two for ProsQA, K for Stage B).

    Args:
        logp: (N, V) log-probabilities at the concept (answer) position.
        options: (N, K) candidate token ids, in question order.
    Returns:
        (N, K) log-probabilities that sum (in probability) to 1 per row.
    """
    return logp.gather(-1, options).float().log_softmax(-1)


def parent_counts(graph: dict) -> tuple[int, int]:
    """Number of incoming edges ("parents") of the target and of the wrong candidate."""
    target, neg = graph["target"], graph["neg_target"]
    heads = [v for _, v in graph["edges"]]
    return heads.count(target), heads.count(neg)


def fewer_parents_rule(graph: dict) -> float:
    """1.0 if the "fewer parents" rule picks the target, 0.0 if it picks the wrong
    candidate, 0.5 on a tie (a coin flip)."""
    target, neg = parent_counts(graph)
    return 1.0 if target < neg else 0.0 if target > neg else 0.5


def answer_exact_match(logp: torch.Tensor, answer_labels: torch.Tensor) -> torch.Tensor:
    """(N,) bool: argmax equals the label at every position whose label is not -100."""
    hit = (logp.argmax(-1) == answer_labels) | (answer_labels == IGNORE_INDEX)
    return hit.all(-1)


def shot_accuracy(p_gold: torch.Tensor, shots: Sequence[int], repeats: int,
                  seed: int) -> dict[str, dict[str, float]]:
    """Accuracy when each prediction is a majority vote over `k` sampled outcomes.

    For each example, the number of votes for the gold option is Binomial(k, p_gold).
    The prediction is correct if the gold option gets more than half of the votes; an
    exact tie (even k) is settled by a fair coin from the same seeded generator.

    Returns:
        {str(k): {"mean": ..., "std": ...}} over `repeats` repetitions (sample std).
    """
    generator = torch.Generator().manual_seed(seed)
    p = p_gold.detach().double().cpu().clamp(0.0, 1.0)
    out: dict[str, dict[str, float]] = {}
    for k in shots:
        accs = []
        for _ in range(repeats):
            votes = torch.binomial(torch.full_like(p, float(k)), p, generator=generator)
            coin = torch.rand(p.shape, generator=generator, dtype=torch.float64) < 0.5
            correct = (2 * votes > k) | ((2 * votes == k) & coin)
            accs.append(correct.double().mean().item())
        out[str(k)] = {"mean": statistics.fmean(accs),
                       "std": statistics.stdev(accs) if len(accs) > 1 else 0.0}
    return out


Bins = Sequence[tuple[int | None, int | None]]


def bin_name(lo: int | None, hi: int | None) -> str:
    """'<=21', '22-23' or '>=24' for an open or closed bucket."""
    return f"<={hi}" if lo is None else (f">={lo}" if hi is None else f"{lo}-{hi}")


def bin_label(value: int, bins: Bins) -> str:
    """Name of the bucket holding `value`."""
    for lo, hi in bins:
        if (lo is None or value >= lo) and (hi is None or value <= hi):
            return bin_name(lo, hi)
    raise ValueError(f"{value} is in none of the bins {bins}")


def breakdown(rows: Sequence[dict[str, Any]], key: str, bins: Bins | None = None) -> dict[str, dict[str, float]]:
    """Accuracy and exact match per value of `rows[i][key]` (or per bucket), in ascending order."""
    groups: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row[key] if bins is None else bin_label(row[key], bins), []).append(row)
    order = sorted(groups) if bins is None else [n for n in (bin_name(*b) for b in bins) if n in groups]
    return {str(g): {"n": len(groups[g]),
                     "acc": statistics.fmean(r["correct"] for r in groups[g]),
                     "exact_match": statistics.fmean(r["exact_match"] for r in groups[g])}
            for g in order}


# --------------------------------------------------------------------------------------
# Greedy chain-of-thought generation (cot format)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def generate_cot(model: nn.Module, prompts: Sequence[Sequence[int]], budgets: Sequence[int],
                 tok: WordTokenizer, device: torch.device) -> tuple[list[list[int]], list[bool]]:
    """Greedy generation after `<bos> question <cot>`, batched, without a KV cache.

    Rows are right-padded; each row keeps its own write position, and the causal mask means
    a row's last real token never sees the padding after it.

    Args:
        prompts: `<bos> question` token ids per example (`<cot>` is appended here).
        budgets: the most tokens each row may generate (including its `</cot>`).
    Returns:
        (generated chain tokens without `</cot>`, forced-ending flag) per row.
    """
    B = len(prompts)
    starts = [[*p, tok.cot_id] for p in prompts]
    lengths = torch.tensor([len(s) for s in starts], device=device)
    budget = torch.tensor(list(budgets), device=device)
    buf = torch.full((B, int(lengths.max()) + int(budget.max())), tok.pad_id, dtype=torch.long, device=device)
    for row, s in enumerate(starts):
        buf[row, : len(s)] = torch.tensor(s, device=device)
    n_gen = torch.zeros(B, dtype=torch.long, device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    forced = torch.zeros(B, dtype=torch.bool, device=device)
    rows = torch.arange(B, device=device)
    while not bool(done.all()):
        logp, _ = model(buf[:, : int(lengths[~done].max())])
        nxt = logp[rows, (lengths - 1).clamp(max=logp.shape[1] - 1)].argmax(-1)
        active = ~done
        n_gen = n_gen + active.long()                       # the token just generated
        natural = active & (nxt == tok.end_cot_id)
        early = active & ((nxt == tok.ans_id) | (nxt == tok.eos_id))
        keep = active & ~natural & ~early
        buf[rows[keep], lengths[keep]] = nxt[keep]
        lengths = lengths + keep.long()
        out_of_budget = keep & (n_gen >= budget)
        forced |= early | out_of_budget
        done |= natural | early | out_of_budget
    generated = [buf[r, len(starts[r]): int(lengths[r])].tolist() for r in range(B)]
    return generated, forced.tolist()


def cot_budget(prompt_len: int, answer_len: int, max_cot_tokens: int, max_len: int) -> int:
    """Generation budget so that `prompt <cot> chain </cot> <ans> answer <eos>` still fits:
    the model input (sequence minus its last token) must be at most `max_len` long."""
    room = max_len + 1 - (prompt_len + 1 + 2 + answer_len + 1)
    return max(1, min(max_cot_tokens, room))


# --------------------------------------------------------------------------------------
# Full evaluation
# --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: nn.Module, dataset: ProsQADataset, device: torch.device, *,
             batch_size: int = 64, max_cot_tokens: int = 128, max_len: int = 512,
             amp: bool = False, shots: Sequence[int] = (), shot_repeats: int = 5,
             seed: int = 0) -> EvalResult:
    """Evaluate `model` on every example of `dataset` with the section 5 protocol.

    `amp` runs the forward passes under fp16 autocast (CUDA only). Shot sampling runs only
    when `shots` is non-empty (the trainer skips it during training).
    """
    tok, fmt = dataset.tokenizer, dataset.fmt
    was_training = model.training
    model.eval()
    autocast = (torch.autocast(device_type=device.type, dtype=torch.float16)
                if amp and device.type == "cuda" else contextlib.nullcontext())
    rows: list[dict[str, Any]] = []
    lm_nll, lm_tokens, nll2 = 0.0, 0, 0.0
    for start in range(0, len(dataset), batch_size):
        index = list(range(start, min(start + batch_size, len(dataset))))
        items = [dataset[i] for i in index]
        gold = {k: v.to(device) for k, v in collate(items, tok.pad_id).items()}
        with autocast:
            logp, loss_sum = model(gold["input_ids"], gold["labels"], reduction="sum")
        lm_nll += float(loss_sum)
        lm_tokens += int((gold["labels"] != IGNORE_INDEX).sum())

        records = [dataset.records[i] for i in index]
        layouts = [dataset.encoded[i] for i in index]          # this split's (fixed) layouts
        prompts = [e.seq[: e.prompt_len] for e in layouts]
        if fmt == "no_cot":
            chains, forced = [[] for _ in index], [False] * len(index)
            seqs = [e.seq for e in layouts]
            ans_pos = [len(p) for p in prompts]
        else:
            budgets = [cot_budget(len(p), len(e.answer), max_cot_tokens, max_len)
                       for p, e in zip(prompts, layouts)]
            with autocast:
                chains, forced = generate_cot(model, prompts, budgets, tok, device)
            seqs = [[*p, tok.cot_id, *c, tok.end_cot_id, tok.ans_id, *e.answer, tok.eos_id]
                    for p, c, e in zip(prompts, chains, layouts)]
            ans_pos = [len(p) + 1 + len(c) + 1 for p, c in zip(prompts, chains)]
            inputs = torch.full((len(seqs), max(len(s) for s in seqs) - 1), tok.pad_id,
                                dtype=torch.long, device=device)
            for row, s in enumerate(seqs):
                inputs[row, : len(s) - 1] = torch.tensor(s[:-1], device=device)
            with autocast:
                logp, _ = model(inputs)

        # Labels only on the answer span: positions t >= <ans> predict answer tokens and <eos>.
        answer_labels = torch.full(logp.shape[:2], IGNORE_INDEX, dtype=torch.long, device=device)
        for row, (s, a) in enumerate(zip(seqs, ans_pos)):
            answer_labels[row, a: len(s) - 1] = torch.tensor(s[a + 1:], device=device)
        concept = torch.tensor([a + e.answer_concept for a, e in zip(ans_pos, layouts)], device=device)
        rows_t = torch.arange(len(index), device=device)
        two = restricted_collapse(logp[rows_t, concept], gold["options"])   # (N, 2) log-probs
        pred = two.argmax(-1)
        label = gold["label"]
        p_gold = two.exp()[rows_t, label]
        em = answer_exact_match(logp, answer_labels)
        nll2 -= float(two[rows_t, label].sum())
        for j, (record, e) in enumerate(zip(records, layouts)):
            parents_target, parents_neg = parent_counts(record["graph"])
            rows.append({
                "idx": record["idx"], **{k: record["meta"][k] for k in ("n_steps", "n_nodes", "n_edges")},
                "option_0": tok.itos[e.options[0]], "option_1": tok.itos[e.options[1]],
                "label": e.label, "pred": int(pred[j]), "correct": int(pred[j] == label[j]),
                "p_gold": float(p_gold[j]), "exact_match": int(em[j]), "forced_end": int(forced[j]),
                "cot_tokens": len(chains[j]), "parents_target": parents_target, "parents_neg": parents_neg,
                "rule_correct": fewer_parents_rule(record["graph"]),
                "cot": tok.decode(chains[j]) if fmt == "cot" else "",
            })
    model.train(was_training)

    n = len(rows)
    rule_wrong = [r for r in rows if r["rule_correct"] == 0.0]
    rule_tie = [r for r in rows if r["rule_correct"] == 0.5]
    metrics: dict[str, Any] = {
        "n": n,
        "acc": statistics.fmean(r["correct"] for r in rows),
        "rule_acc": statistics.fmean(r["rule_correct"] for r in rows),
        "n_rule_wrong": len(rule_wrong),
        "acc_rule_wrong": subset_acc(rule_wrong),
        "n_rule_tie": len(rule_tie),
        "acc_rule_tie": subset_acc(rule_tie),
        "n_rule_not_right": len(rule_wrong) + len(rule_tie),
        "acc_rule_not_right": subset_acc(rule_wrong + rule_tie),
        "nll2": nll2 / n,
        "lm_loss": lm_nll / max(lm_tokens, 1),
        "exact_match": statistics.fmean(r["exact_match"] for r in rows),
        "forced_end_rate": statistics.fmean(r["forced_end"] for r in rows) if fmt == "cot" else None,
        "mean_cot_tokens": statistics.fmean(r["cot_tokens"] for r in rows) if fmt == "cot" else None,
        "by_steps": breakdown(rows, "n_steps"),
        "by_nodes": breakdown(rows, "n_nodes", NODE_BINS),
        "by_edges": breakdown(rows, "n_edges", EDGE_BINS),
    }
    if shots:
        p = torch.tensor([r["p_gold"] for r in rows])
        metrics["shots"] = shot_accuracy(p, shots, shot_repeats, seed)
    return EvalResult(metrics=metrics, rows=rows)


def subset_acc(rows: Sequence[dict[str, Any]]) -> float | None:
    """Mean accuracy of a subset of rows, or None when it is empty."""
    return statistics.fmean(r["correct"] for r in rows) if rows else None


def format_metrics(name: str, m: dict[str, Any]) -> str:
    """A readable multi-line summary of one evaluation (block)."""
    hops = ""
    if m.get("hops") is not None:
        hops = f" hops {m['hops']}" + (" (held out of training)" if m.get("held_out") else "")
    lines = [f"[{name}]{hops} n={m['n']}  acc={m['acc']:.4f}  exact_match={m['exact_match']:.4f}  "
             f"nll2={m['nll2']:.4f}  lm_loss={m['lm_loss']:.4f}"]
    if "rule_acc" in m:                      # absent in records written before 2026-12-11
        lines.append(f"  acc on rule-wrong problems: {fmt_acc(m['acc_rule_wrong'])} (n={m['n_rule_wrong']})   "
                     f"fewer-parents rule: {m['rule_acc']:.4f}")
    if "acc_rule_tie" in m:                  # absent in records written before 2026-12-12
        lines.append(f"  acc on rule ties: {fmt_acc(m['acc_rule_tie'])} (n={m['n_rule_tie']})   "
                     f"rule not right (wrong or tied): {fmt_acc(m['acc_rule_not_right'])} "
                     f"(n={m['n_rule_not_right']})")
    if m.get("forced_end_rate") is not None:
        lines.append(f"  forced endings: {m['forced_end_rate']:.3f}   mean chain length: "
                     f"{m['mean_cot_tokens']:.1f} tokens")
    for key, title in (("by_steps", "steps"), ("by_nodes", "nodes"), ("by_edges", "edges")):
        parts = [f"{g}: {v['acc']:.3f} (n={v['n']})" for g, v in m[key].items()]
        lines.append(f"  acc by {title:<5}: " + "   ".join(parts))
    if "shots" in m:
        parts = [f"{k}: {v['mean']:.3f}±{v['std']:.3f}" for k, v in m["shots"].items()]
        lines.append("  acc vs shots: " + "   ".join(parts))
    return "\n".join(lines)


def fmt_acc(value: float | None) -> str:
    """An accuracy with 4 decimals, or "n/a" when the subset is empty."""
    return "n/a" if value is None else f"{value:.4f}"


def strip_nan(value: Any) -> Any:
    """Replace NaN/inf with None so metrics stay valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: strip_nan(v) for k, v in value.items()}
    return value


def main(argv: list[str] | None = None) -> None:
    """Evaluate a run's best checkpoint on `eval.split` and write predictions_<split>.csv."""
    from qair.config import cli_config
    from qair.train import build_datasets, evaluate_block, pick_device
    from qair.models.registry import build_model
    from qair.paths import resolve_paths
    from qair.utils.ckpt import load_checkpoint
    from qair.utils.logging import write_csv

    cfg = cli_config(argv, description=main.__doc__, require_file=True)
    paths = resolve_paths(cfg.paths)
    device = pick_device()
    data = build_datasets(cfg, paths)
    best = paths.run_dir(cfg.run_name) / "best.pt"
    if not best.exists():
        raise SystemExit(f"no checkpoint at {best}; train the run first")
    model = build_model(cfg.model, len(data.tokenizer.itos)).to(device)
    model.load_state_dict(load_checkpoint(best)["model"])
    amp = cfg.train.amp and device.type == "cuda"
    print(f"run {cfg.run_name}, checkpoint {best}")
    for name, dataset in data.blocks(cfg.eval.split):
        result = evaluate_block(model, dataset, name, cfg, device, amp)
        out = paths.results / cfg.run_name / f"predictions_{name}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        write_csv(out, result.rows, PREDICTION_FIELDS)
        print(format_metrics(name, result.metrics))
        print(f"predictions -> {out}")


if __name__ == "__main__":
    main()
