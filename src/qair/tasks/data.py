"""Stage B data for training and evaluation (CLAUDE.md section 7, "Stage B").

`build_synth_data(cfg)` generates the task's suite (deterministic: the generator version
and the split seeds fix every problem; about 2 s, so it is regenerated per run instead of
cached) and wraps each split as a `SynthDataset`. The suite's `fingerprint` (a hash of
every problem) is logged with every run and recorded when the generators are frozen.

Training re-lays out each problem every epoch (new fact and candidate order) as a pure
function of (seed, epoch, example index), so a resumed run sees exactly the same inputs.
Evaluation uses each problem's stored (generation-time random) order.

`evaluate_synth` applies the K-candidate restricted collapse at the answer position: the
model's distribution over the vocabulary there, renormalised over the K candidates.
"""
from __future__ import annotations

import functools
import math
import random
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Callable, Sequence

import torch
from torch import nn

from qair.eval import restricted_collapse
from qair.tasks import get_task
from qair.tasks.core import (Encoded, Problem, Suite, build_suite, collate, encode, exact_key, fingerprint,
                             fresh_train, relayout)

N_TRAIN = 32_000          # the largest training set; smaller N are its prefixes (nested)
N_VALID = 2_000
N_OOD = 2_000
N_TEST: int | None = None  # None: the task's own N_TEST (T1 5k, T3 10k); tests set smaller sizes
SPLIT_NAMES = ("valid", "test", "ood")
PREDICTION_FIELDS = ("idx", "stratum", "answer_index", "pred_index", "correct", "p_answer", "lm_nll",
                     "pred_status")


@dataclass
class SynthDataset:
    """One split of a task, encoded on the fly. With `reshuffle`, item i of epoch e is the
    problem re-laid out by `random.Random(f"{seed}:{e}:{i}")`. With `fresh` (training only,
    `data.fresh_each_epoch`), epoch e >= 1 trains on `fresh(e)`, new problems; epoch 0 on
    the given ones."""

    problems: list[Problem]
    fmt: str
    layout: str = "random"
    query_position: str = "separate"
    reshuffle: bool = False
    seed: int = 0
    epoch: int | None = None
    fresh: Callable[[int], list[Problem]] | None = None
    base: list[Problem] | None = None          # epoch 0's problems, kept when `fresh` is set

    def __len__(self) -> int:
        return len(self.problems)

    def set_epoch(self, seed: int, epoch: int) -> None:
        if self.fresh is not None:
            if self.base is None:
                self.base = self.problems
            self.problems = self.base if epoch == 0 else self.fresh(epoch)
        if self.reshuffle:
            self.seed, self.epoch = seed, epoch

    def problem(self, i: int) -> Problem:
        p = self.problems[i]
        if self.reshuffle and self.epoch is not None:
            p = relayout(p, random.Random(f"{self.seed}:{self.epoch}:{i}"))
        return p

    def __getitem__(self, i: int) -> Encoded:
        return encode(self.problem(i), self.fmt, self.layout, self.query_position)

    def collate(self, items: Sequence[Encoded]) -> dict[str, torch.Tensor]:
        return collate(items, self.fmt)


@dataclass
class SynthData:
    """The splits of one Stage B run. `train` is re-laid out every epoch (if the config
    says so); `train_fixed` holds the same problems in their stored order."""

    task: ModuleType
    suite: Suite
    fingerprint: str
    knobs: dict[str, Any]
    train: SynthDataset
    train_fixed: SynthDataset
    splits: dict[str, SynthDataset] = field(default_factory=dict)

    def by_name(self, name: str) -> SynthDataset:
        return self.train_fixed if name == "train" else self.splits[name]


@functools.lru_cache(maxsize=4)
def _suite(task_name: str, knobs: tuple, strata: tuple | None) -> tuple[Suite, str]:
    """The suite of a task, built once per process (tests and the benchmark build several
    trainers on the same suite)."""
    suite = build_suite(get_task(task_name), n_train=N_TRAIN, n_valid=N_VALID, n_test=N_TEST, n_ood=N_OOD,
                        knobs=dict(knobs), strata=strata)
    return suite, fingerprint(suite)


def suite_for(cfg: Any) -> tuple[Suite, str]:
    """The suite of `cfg.data.name` with `cfg.data.task_knobs`, and its fingerprint."""
    knobs = dict(cfg.data.task_knobs)
    strata = knobs.pop("strata", None)
    return _suite(cfg.data.name, tuple(sorted(knobs.items())), tuple(strata) if strata else None)


def build_synth_data(cfg: Any) -> SynthData:
    """Generate the suite of `cfg.data.name` and lay out its splits for `cfg`.

    `data.train_subset` is N: "full" means N_TRAIN, an integer a prefix of the training set
    (so 2k is inside 8k inside 32k).
    """
    d = cfg.data
    task = get_task(d.name)
    suite, fp = suite_for(cfg)
    n = N_TRAIN if d.train_subset == "full" else int(d.train_subset)
    train = suite.train_set(n)
    make = functools.partial(SynthDataset, fmt=d.format, layout=d.layout, query_position=d.query_position)
    fresh = None
    if d.fresh_each_epoch:                 # unlimited data: new problems every epoch (diagnostic)
        knobs = dict(d.task_knobs)
        strata = knobs.pop("strata", None)
        held_out = frozenset(exact_key(p) for s in SPLIT_NAMES for p in suite.splits[s])
        fresh = functools.partial(fresh_train, task, n, knobs=knobs, strata=strata, exclude=held_out)
    return SynthData(task=task, suite=suite, fingerprint=fp, knobs=dict(d.task_knobs),
                     train=make(train, reshuffle=d.reshuffle_each_epoch, fresh=fresh), train_fixed=make(train),
                     splits={s: make(suite.splits[s]) for s in SPLIT_NAMES})


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
@dataclass
class SynthEval:
    metrics: dict[str, Any]
    rows: list[dict[str, Any]]


@torch.no_grad()
def evaluate_synth(model: nn.Module, dataset: SynthDataset, device: torch.device, *,
                   batch_size: int = 256, amp: bool = False) -> SynthEval:
    """K-candidate restricted collapse on every problem of `dataset` (stored order).

    Metrics: `acc`; `lm_loss`, the NLL of the answer over the whole vocabulary at the
    answer position (the training loss, used to break ties between checkpoints); `nll_k`,
    the NLL over the K candidates; `by_stratum`, the accuracy per stratum; `acc_dose` (T3),
    the accuracy on d >= 1; `wrong_status`, the share of wrong picks by the status of the
    picked candidate (T3: decoy / excluded-only / unsupported).
    """
    was_training = model.training
    model.eval()
    rows: list[dict[str, Any]] = []
    try:
        for start in range(0, len(dataset), batch_size):
            index = list(range(start, min(start + batch_size, len(dataset))))
            batch = dataset.collate([dataset[i] for i in index])
            ids = batch["input_ids"].to(device)
            with (torch.autocast(device_type="cuda", dtype=torch.float16) if amp and device.type == "cuda"
                  else torch.autocast(device_type=device.type, enabled=False)):
                logp, _ = model(ids)
            pos = batch["answer_pos"].to(device)
            at_answer = logp[torch.arange(len(index), device=device), pos].float()
            options, gold = batch["options"].to(device), batch["gold"].to(device)
            lm_nll = -at_answer.gather(-1, options.gather(-1, gold[:, None])).squeeze(-1)
            restricted = restricted_collapse(at_answer, options)
            pred = restricted.argmax(-1)
            p_answer = restricted.gather(-1, gold[:, None]).squeeze(-1).exp()
            for j, i in enumerate(index):
                p = dataset.problem(i)
                k = int(pred[j])
                rows.append({"idx": i, "stratum": p.stratum, "answer_index": int(gold[j]), "pred_index": k,
                             "correct": int(k == int(gold[j])), "p_answer": float(p_answer[j]),
                             "lm_nll": float(lm_nll[j]), "pred_status": p.status[k] if p.status else ""})
    finally:
        model.train(was_training)
    return SynthEval(summarise(rows, dataset.problems[0].task if dataset.problems else ""), rows)


def summarise(rows: Sequence[dict[str, Any]], task: str) -> dict[str, Any]:
    """The metrics of `evaluate_synth` from its per-problem rows."""
    def acc(rs: Sequence[dict[str, Any]]) -> float | None:
        return sum(r["correct"] for r in rs) / len(rs) if rs else None

    strata = sorted({r["stratum"] for r in rows})
    wrong = [r for r in rows if not r["correct"]]
    statuses = sorted({r["pred_status"] for r in wrong if r["pred_status"]})
    metrics: dict[str, Any] = {
        "n": len(rows), "acc": acc(rows),
        "lm_loss": sum(r["lm_nll"] for r in rows) / len(rows),
        "nll_k": -sum(math.log(max(r["p_answer"], 1e-12)) for r in rows) / len(rows),
        "by_stratum": {str(s): acc([r for r in rows if r["stratum"] == s]) for s in strata},
        "wrong_status": {s: sum(r["pred_status"] == s for r in wrong) / len(wrong) for s in statuses},
    }
    if task.startswith("t3"):
        metrics["acc_dose"] = acc([r for r in rows if r["stratum"] >= 1])
    return metrics


def format_synth(name: str, m: dict[str, Any]) -> str:
    """One line: accuracy, per-stratum accuracy and losses."""
    per = " ".join(f"{s}:{100 * a:.1f}" for s, a in m["by_stratum"].items())
    dose = f", d>=1 {100 * m['acc_dose']:.1f}%" if m.get("acc_dose") is not None else ""
    return (f"{name}: acc {100 * m['acc']:.1f}%{dose} | by stratum {per} | lm {m['lm_loss']:.3f}, "
            f"nll_K {m['nll_k']:.3f} (n={m['n']})")
