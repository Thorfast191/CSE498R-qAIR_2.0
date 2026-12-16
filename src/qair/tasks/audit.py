"""The pre-registered shortcut audit of a Stage B task (CLAUDE.md section 7), run before
any model is trained on it. Everything is evaluated on the valid split:

1. Heuristics: each rule that skips part of the reasoning must match its designed floor
   (the task module's `floors`) within 3 points, or stay below it when the floor is an
   upper bound (the module's `UPPER_BOUNDS`).
2. Logistic regression on surface features: a conditional logit that scores each
   candidate from features needing no reasoning (mentions per relation, positions, fact
   counts of linked properties) and picks the best. Must stay within 3 points of chance.
   A small MLP scorer on the same features is reported too (descriptive, stronger).
3. A 1-layer softmax transformer (the Stage B width, one layer) trained on the N = 8k
   training set. With one layer the answer position cannot compose the query with the
   facts, so it must stay within 3 points of chance.

If a check fails, the generator is fixed before calibration (and the audit re-run).

    python -m qair.tasks.audit t3                          # T3 version 2 (used)
    python -m qair.tasks.audit t3v1 --set balance=true     # the failed version 1 (record)
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import dataclass
from statistics import mean
from types import ModuleType
from typing import Sequence

import torch
from torch import nn

from qair.config import ModelConfig
from qair.eval import restricted_collapse
from qair.models.registry import build_model
from qair.tasks import get_task
from qair.tasks.core import FORMATS, VOCAB_SIZE, Problem, Suite, build_suite, by_stratum, collate, encode, relayout

TOLERANCE = 0.03          # points (as a fraction) allowed around a floor or chance
AUDIT_N_TRAIN = 8_000


@dataclass
class Check:
    name: str
    acc: float
    floor: float
    per_stratum: dict[int, float]
    binding: bool = True          # False: reported, not part of the pass/fail decision
    bound: bool = False           # True: the floor is an upper bound (acc must not exceed it)

    @property
    def passed(self) -> bool:
        if self.bound:
            return self.acc <= self.floor + TOLERANCE
        return abs(self.acc - self.floor) <= TOLERANCE


# --------------------------------------------------------------------------------------
# 1. Heuristics
# --------------------------------------------------------------------------------------
def heuristic_checks(task: ModuleType, problems: Sequence[Problem], knobs: dict) -> list[Check]:
    scores = [task.heuristics(p) for p in problems]
    groups = by_stratum(problems)
    checks = []
    for name in scores[0]:
        floor = mean(task.floors(p.stratum, **knobs)[name] for p in problems)
        per = {d: mean(task.heuristics(p)[name] for p in ps) for d, ps in groups.items()}
        bound = name in getattr(task, "UPPER_BOUNDS", ())
        checks.append(Check(f"heuristic: {name}" + (" (<=)" if bound else ""), mean(s[name] for s in scores),
                            floor, per, bound=bound))
    return checks


# --------------------------------------------------------------------------------------
# 2. Surface-feature scorers (conditional logit; small MLP)
# --------------------------------------------------------------------------------------
def feature_tensor(task: ModuleType, problems: Sequence[Problem]) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.tensor([task.surface_features(p) for p in problems], dtype=torch.float32)   # (N, K, F)
    y = torch.tensor([p.answer_index for p in problems])
    return x, y


def fit_scorer(scorer: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int = 600, lr: float = 0.05) -> nn.Module:
    """Full-batch Adam on the softmax-over-candidates likelihood."""
    opt = torch.optim.Adam(scorer.parameters(), lr=lr)
    for _ in range(steps):
        loss = nn.functional.cross_entropy(scorer(x).squeeze(-1), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return scorer


def scorer_checks(task: ModuleType, train: Sequence[Problem], valid: Sequence[Problem], chance: float,
                  seed: int = 0) -> list[Check]:
    xt, yt = feature_tensor(task, train)
    xv, yv = feature_tensor(task, valid)
    mu, sd = xt.flatten(0, 1).mean(0), xt.flatten(0, 1).std(0).clamp_min(1e-6)
    xt, xv = (xt - mu) / sd, (xv - mu) / sd
    torch.manual_seed(seed)
    f = xt.shape[-1]
    scorers = {"logistic regression on surface features": (nn.Linear(f, 1), True),
               "MLP on surface features (descriptive)": (nn.Sequential(nn.Linear(f, 64), nn.ReLU(), nn.Linear(64, 1)), False)}
    checks = []
    for name, (scorer, binding) in scorers.items():
        fit_scorer(scorer, xt, yt)
        with torch.no_grad():
            correct = (scorer(xv).squeeze(-1).argmax(-1) == yv).float()
        per = {d: correct[[i for i, p in enumerate(valid) if p.stratum == d]].mean().item()
               for d in by_stratum(valid)}
        checks.append(Check(name, correct.mean().item(), chance, per, binding))
    return checks


# --------------------------------------------------------------------------------------
# 3. A 1-layer softmax transformer
# --------------------------------------------------------------------------------------
def one_layer_check(train: Sequence[Problem], valid: Sequence[Problem], fmt: str, chance: float,
                    steps: int, seed: int = 0, batch: int = 64, lr: float = 1e-3) -> Check:
    """Train a 1-layer softmax GPT (4 heads x 32, the Stage B width) on `train`, with a
    new fact and candidate order every time a problem is drawn; evaluate on `valid`."""
    torch.manual_seed(seed)
    cfg = ModelConfig(name="softmax_gpt", n_qubits=5, n_heads=4, n_layers=1, max_len=512, dropout=0.0,
                      tie_embeddings=True, activation="gelu_tanh", input_slots=3 if fmt == "slots" else 1)
    model = build_model(cfg, VOCAB_SIZE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.01)
    rng = random.Random(seed)
    model.train()
    for _ in range(steps):
        b = collate([encode(relayout(p, rng), fmt) for p in rng.sample(train, batch)], fmt)
        _, loss = model(b["input_ids"], b["labels"])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    correct = []
    with torch.no_grad():
        for i in range(0, len(valid), 256):
            b = collate([encode(p, fmt) for p in valid[i:i + 256]], fmt)
            logp, _ = model(b["input_ids"])
            at_answer = logp[torch.arange(len(b["gold"])), b["answer_pos"]]
            correct += (restricted_collapse(at_answer, b["options"]).argmax(-1) == b["gold"]).tolist()
    per = {d: mean(c for c, p in zip(correct, valid) if p.stratum == d) for d in by_stratum(valid)}
    return Check(f"1-layer softmax model ({fmt}, {steps} steps)", mean(correct), chance, per)


# --------------------------------------------------------------------------------------
def audit(task_name: str, knobs: dict, fmt: str = "slots", steps: int = 3000, seed: int = 0) -> tuple[Suite, list[Check]]:
    task = get_task(task_name)
    suite = build_suite(task, knobs=knobs)
    train, valid = suite.train_set(AUDIT_N_TRAIN), suite.splits["valid"]
    chance = mean(1 / len(p.candidates) for p in valid)
    checks = heuristic_checks(task, valid, knobs)
    checks += scorer_checks(task, train, valid, chance, seed)
    checks.append(one_layer_check(train, valid, fmt, chance, steps, seed))
    return suite, checks


def report(task_name: str, knobs: dict, suite: Suite, checks: list[Check]) -> str:
    strata = sorted(checks[0].per_stratum)
    task = get_task(task_name)
    lines = [f"Shortcut audit: {task_name} (version {task.version}), settings {knobs or 'default'}",
             "  sizes " + ", ".join(f"{k} {len(v):,}" for k, v in suite.splits.items())
             + "; duplicates removed " + ", ".join(f"{k} {v}" for k, v in suite.removed.items()),
             f"  {'check (valid split)':48s} {'acc':>6s} {'floor':>6s}  ok   per stratum " + " ".join(f"{d:>5}" for d in strata)]
    for c in checks:
        ok = ("yes" if c.passed else "NO") if c.binding else "(n/a)"
        lines.append(f"  {c.name:48s} {100 * c.acc:6.1f} {100 * c.floor:6.1f}  {ok:4s} {'':11s} "
                     + " ".join(f"{100 * c.per_stratum.get(d, float('nan')):5.1f}" for d in strata))
    verdict = all(c.passed for c in checks if c.binding)
    lines.append(f"  -> {'PASS' if verdict else 'FAIL'}: every binding check within {100 * TOLERANCE:.0f} points of its floor"
                 if verdict else f"  -> FAIL: fix the generator before calibration")
    return "\n".join(lines)


def parse_knob(text: str) -> tuple[str, object]:
    key, _, value = text.partition("=")
    if value.lower() in ("true", "false"):
        return key, value.lower() == "true"
    return key, int(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("--set", nargs="*", default=[], metavar="KNOB=VALUE", help="generator options")
    parser.add_argument("--format", choices=FORMATS, default="slots")
    parser.add_argument("--steps", type=int, default=3000, help="training steps of the 1-layer model")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    knobs = dict(parse_knob(k) for k in args.set)
    t0 = time.time()
    suite, checks = audit(args.task, knobs, args.format, args.steps, args.seed)
    print(report(args.task, knobs, suite, checks))
    print(f"  ({time.time() - t0:.0f} s)")
    return 0 if all(c.passed for c in checks if c.binding) else 1


if __name__ == "__main__":
    sys.exit(main())
