"""CPU pre-flight (Phase 3a): can Born-normalised interference attention learn retrieval?

Two retrieval tasks, with fresh random sequences at every step (infinite data: nothing can
be memorised), accuracy on a fixed held-out set, chance 1/V:

  `recall` (default): one-hop content retrieval. Each (key, value) pair is one token:
      <bos> p(k1,v1) p(k2,v2) ... p(kP,vP) [Q] kq   ->   vq
    P distinct keys out of K, values out of V. One attention step that selects the pair
    whose key matches the query answers it. This is the question for Born attention: can
    weights |a|^(2 beta) / sum |a|^(2 beta) over unit states select one item out of P?
  `induction`: the same with keys and values as separate tokens,
      <bos> k1 v1 k2 v2 ... kP vP [Q] kq   ->   vq
    which needs two composed attention steps (bind each value to its key through
    positions, then match). Kept for the record: at this tiny scale even the softmax
    baseline stayed at the "some in-context value" plateau (25% at P = 4) for 30,000
    steps, so it tests circuit formation, not Born retrieval (2026-12-12 calibration).

Every model is built with the real code (`qair.models.registry.build_model`), at a tiny
shape: 4 heads x 2**4 = 64 wide ("4 qubits" per head, exactly simulated), 2 layers.

The sharpness budget. In a real zhu_sym run (AdamW, lr 1e-4, about 17,400 steps) an Adam
update moves a parameter by at most about lr per step, so log beta can move by at most
about 1.74 (beta between ~0.18 and ~5.7). This toy uses a larger lr to train in minutes, so
by default the sharpness / temperature parameters get their own learning rate,
`beta_budget / steps`, which gives them the same reach as in the real run. The `free beta`
variant lifts that cap, to see whether the budget is what limits Born attention.

Decision rule, fixed before running (Phase 3a plan): if Q1-circuit reaches the pass
accuracy under the real-run budget, beta stays as specified (exp(s), s = 0, the recipe's
lr). If it passes only with free beta, report before any T4 run. If it does not pass at
all, STOP and report (Born attention cannot learn retrieval in this form).

History (CLAUDE.md section 12): Q1 as first specified (polar encoding, Born head) failed
(17-25%). A one-change-at-a-time ladder from softmax to Q1 located two causes: the polar
encoding and the Born output head. Amendment A-1 (2026-12-13) replaced the encoding
(`model.encoding=linear`, now the default; `Q1 polar` keeps the original for the record).
The head is chosen with `--head`: `softmax` (the default, as in every model since
decision D2) gives the quantum variants the softmax baseline's head, so only the attention
is tested; A-1 passed this on 3 seeds. `born` uses the Born head (with its 2026-12-13
initialisation it passed on 1 of 3 seeds, so it is not the main model's head).

    python scripts/preflight_retrieval.py                  # all variants, a few minutes on CPU
    python scripts/preflight_retrieval.py --steps 300 --variants softmax Q1-circuit   # quick look
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from qair.config import ModelConfig
from qair.models.quantum_gpt import attention_stats
from qair.models.registry import build_model
from qair.utils.params import count_real_params

PAD, BOS, QUERY = 0, 1, 2
REAL_RUN_BETA_BUDGET = 300 * 58 * 1e-4      # epochs x steps per epoch x lr of a zhu_sym run
SHARPNESS_NAMES = ("log_sharpness", "log_temperature")

TINY = ModelConfig(n_qubits=4, n_heads=4, n_layers=2, max_len=64, dropout=0.0, activation="gelu_tanh")
VARIANTS: dict[str, tuple[ModelConfig, bool]] = {   # name -> (model, free beta?)
    "softmax": (replace(TINY, name="softmax_gpt"), False),
    "Q1-circuit": (replace(TINY, name="quantum_gpt"), False),
    "A1": (replace(TINY, name="quantum_gpt", coeff_phase=False), False),
    "A8": (replace(TINY, name="quantum_gpt", mixing="incoherent"), False),
    "Q1-circuit free beta": (replace(TINY, name="quantum_gpt"), True),
    "Q1 polar": (replace(TINY, name="quantum_gpt", encoding="polar"), False),   # as first specified
}


@dataclass
class Task:
    """Retrieval sequences over K key tokens and V value tokens (and, for `recall`, K x V
    pair tokens). Token ids: 0-2 special, then keys, then values, then pairs."""
    n_pairs: int = 16
    n_keys: int = 32
    n_values: int = 16
    kind: str = "recall"          # recall | induction

    @property
    def vocab(self) -> int:
        return 3 + self.n_keys + self.n_values + (self.n_keys * self.n_values if self.kind == "recall" else 0)

    @property
    def length(self) -> int:
        return 1 + (1 if self.kind == "recall" else 2) * self.n_pairs + 2

    def value_token(self, value: torch.Tensor) -> torch.Tensor:
        return value + 3 + self.n_keys

    def pair_token(self, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return 3 + self.n_keys + self.n_values + key * self.n_values + value

    def sample(self, batch: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (input_ids, targets): the loss is on the last position only."""
        keys = torch.rand(batch, self.n_keys, generator=generator).argsort(-1)[:, : self.n_pairs]   # 0..K-1
        values = torch.randint(0, self.n_values, (batch, self.n_pairs), generator=generator)       # 0..V-1
        which = torch.randint(0, self.n_pairs, (batch,), generator=generator)
        rows = torch.arange(batch)
        ids = torch.empty(batch, self.length, dtype=torch.long)
        ids[:, 0] = BOS
        if self.kind == "recall":
            ids[:, 1:-2] = self.pair_token(keys, values)
        else:
            ids[:, 1:-2:2], ids[:, 2:-2:2] = keys + 3, self.value_token(values)
        ids[:, -2] = QUERY
        ids[:, -1] = keys[rows, which] + 3
        targets = torch.full_like(ids, -100)
        targets[:, -1] = self.value_token(values[rows, which])
        return ids, targets


def accuracy(model: torch.nn.Module, ids: torch.Tensor, targets: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logp, _ = model(ids)
    model.train()
    return float((logp[:, -1].argmax(-1) == targets[:, -1]).float().mean())


def run_variant(name: str, task: Task, args: argparse.Namespace, seed: int) -> dict:
    cfg, free_beta = VARIANTS[name]
    if cfg.name == "quantum_gpt":
        cfg = replace(cfg, born_head=getattr(args, "head", "softmax") == "born")
    torch.manual_seed(seed)
    model = build_model(replace(cfg, max_len=task.length), task.vocab)
    sharp = [p for n, p in model.named_parameters() if n.endswith(SHARPNESS_NAMES)]
    rest = [p for n, p in model.named_parameters() if not n.endswith(SHARPNESS_NAMES)]
    sharp_lr = args.lr if free_beta else args.beta_budget / args.steps
    optimizer = torch.optim.AdamW([{"params": rest, "lr": args.lr}, {"params": sharp, "lr": sharp_lr}],
                                  betas=(0.9, 0.999), weight_decay=0.01)
    train_gen = torch.Generator().manual_seed(1000 + seed)
    test_ids, test_targets = task.sample(args.test_size, torch.Generator().manual_seed(999))
    curve: list[tuple[int, float]] = []
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        ids, targets = task.sample(args.batch, train_gen)
        _, loss = model(ids, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"{name}: non-finite loss at step {step}")
        if step % args.eval_every == 0 or step == args.steps:
            curve.append((step, accuracy(model, test_ids, test_targets)))
    seconds = time.perf_counter() - start
    stats = attention_stats(model, test_ids[:256])
    beta = [math.exp(float(p.detach().max())) for p in sharp]
    first_pass = next((s for s, a in curve if a >= args.pass_acc), None)
    return {
        "variant": name, "seed": seed,
        "head": "born" if cfg.name == "quantum_gpt" and cfg.born_head else "softmax",
        "params_real": count_real_params(model), "sharpness_lr": sharp_lr,
        "final_acc": curve[-1][1], "best_acc": max(a for _, a in curve), "steps_to_pass": first_pass,
        "max_beta_per_layer": [round(b, 3) for b in beta],
        "entropy_per_layer": [round(v, 3) for k, v in stats.items() if k.endswith("_entropy")],
        "norm2_per_layer": [round(v, 3) for k, v in stats.items() if k.endswith("_norm2")],
        "curve": curve, "seconds": round(seconds, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--head", choices=("born", "softmax"), default="softmax",
                        help="output head of the quantum variants (softmax: the baseline's head)")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta-budget", type=float, default=REAL_RUN_BETA_BUDGET,
                        help="reach of log beta over the whole run (default: a real zhu_sym run's)")
    parser.add_argument("--task", choices=("recall", "induction"), default="recall")
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--keys", type=int, default=32)
    parser.add_argument("--values", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--test-size", type=int, default=1024)
    parser.add_argument("--pass-acc", type=float, default=0.9)
    parser.add_argument("--out", type=Path, help="write all results as JSON")
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    task = Task(n_pairs=args.pairs, n_keys=args.keys, n_values=args.values, kind=args.task)
    print(f"{task.kind}: {task.n_pairs} pairs, {task.n_keys} keys, {task.n_values} values "
          f"(chance {1 / task.n_values:.3f}), length {task.length}; {args.steps} steps x batch {args.batch}, "
          f"lr {args.lr:g}; log-beta reach {args.beta_budget:.2f} unless 'free beta'; pass = {args.pass_acc:.0%}; "
          f"quantum head: {args.head}")
    results = []
    for name in args.variants:
        for seed in args.seeds:
            r = run_variant(name, task, args, seed)
            results.append(r)
            curve = " ".join(f"{a:.2f}" for _, a in r["curve"])
            print(f"{name:22s} s{seed} [{r['head']} head] acc {r['final_acc']:.3f} (best {r['best_acc']:.3f}, pass at step "
                  f"{r['steps_to_pass']}) beta max/layer {r['max_beta_per_layer']} entropy {r['entropy_per_layer']} "
                  f"norm2 {r['norm2_per_layer']} | {r['params_real']:,} params, {r['seconds']:.0f}s\n"
                  f"{'':22s}    curve (every {args.eval_every} steps): {curve}", flush=True)
    q1 = [r for r in results if r["variant"] == "Q1-circuit"]
    if q1:
        passed = sum(r["best_acc"] >= args.pass_acc for r in q1)
        verdict = (f"PASS ({passed}/{len(q1)} seeds): Q1-circuit learns retrieval under the real-run beta budget"
                   if passed == len(q1) else
                   f"FAIL ({passed}/{len(q1)} seeds pass) under the real-run beta budget: report before any T4 run")
        print(f"{verdict} [{args.head} head]")
    if args.out:
        args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "results": results},
                                       indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
