"""Why A5 does not learn T1 (diagnostic of 2026-12-17; A5 only, never reported as results).

    python -m qair.tasks.diagnose plan   [--only NAME ...] [--steps N] [--set k=v ...]   # print the runs
    python -m qair.tasks.diagnose run    [--only NAME ...] [--steps N] [--set k=v ...]   # train them in turn
    python -m qair.tasks.diagnose report [--only NAME ...] [--steps N] [--set k=v ...]   # the table

The A5 calibration (amendment A-5) left A5 at chance on T1 (25.3 / 25.9%, chance 25%) and
T3, with the validation loss rising from about step 1,000: memorisation, not learning.
Each condition here is A5 on T1 (lr 1e-3, seed 990, at most `--steps` steps, patience
off, so a late escape from chance still shows), changing one thing at a time against the
calibration cell (slots, 2k problems, separate slot tables, the query before the
candidates):
  - data size: 8k and 32k problems, and new problems every epoch (unlimited data);
  - the input format: the token format `s r o |`;
  - exploratory: symbol identity (the object slot shares the subject table,
    `model.slot_symbols`) and the query position (the query last, the answer read at the
    query, `data.query_position`, so the retrieval is one attention step, not two composed).
CPU probes before these runs (P = 8 only, 32k problems, no dropout, one seed): a stock
PyTorch transformer stayed at chance for 3,000 steps like A5 (so not a bug in our model);
A5 in the pre-registered encoding sat at chance until about step 5,000, then reached 100%
on valid; with both exploratory changes it memorised its training set instead (83% on
training batches, 26% on valid at 10,000 steps).
Every evaluation also scores the first 2,000 training problems (`eval.track_train`), so
memorisation shows as train accuracy far above valid. `report` prints the table and saves
it as results/diagnosis_t1.txt under the run root (QAIR_ROOT).

The freeze guard (`qair.tasks.frozen`) lets exp_id "diag..." run A5 only, on the
diagnostic seeds.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from qair.config import Config, load_config
from qair.paths import resolve_paths
from qair.tasks.frozen import DIAGNOSTIC_SEEDS

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "configs" / "experiments" / "stage_b" / "A5_t1.yaml"
SEED = DIAGNOSTIC_SEEDS[0]
STEPS = 20_000
TRACK_TRAIN = 2_000
TOKENS = ["data.format=tokens", "model.input_slots=1"]
# name -> (what it tests, overrides on top of the calibration cell)
CONDITIONS: dict[str, tuple[str, list[str]]] = {
    "slots_2k": ("the calibration cell, with train accuracy", ["data.train_subset=2000"]),
    "slots_8k": ("data size: 4x the problems", ["data.train_subset=8000"]),
    "slots_32k": ("data size: 16x the problems", ["data.train_subset=full"]),
    "slots_fresh": ("data size: new problems every epoch", ["data.train_subset=full", "data.fresh_each_epoch=true"]),
    "tokens_2k": ("the token format", ["data.train_subset=2000", *TOKENS]),
    "tokens_32k": ("the token format, 32k", ["data.train_subset=full", *TOKENS]),
    "shared_32k": ("shared slot symbols", ["data.train_subset=full", "model.slot_symbols=shared"]),
    "qlast_32k": ("query at the answer", ["data.train_subset=full", "data.query_position=answer"]),
    "shared_qlast_32k": ("both", ["data.train_subset=full", "model.slot_symbols=shared",
                                  "data.query_position=answer"]),
}


def run_config(name: str, steps: int = STEPS, overrides: list[str] = ()) -> Config:
    """The config of one diagnostic run (`overrides` go last, e.g. a shorter eval interval)."""
    return load_config(BASE, [f"exp_id=diag_t1_{name}", f"seed={SEED}", "train.lr=1e-3", "train.patience=off",
                              f"train.max_steps={steps}", f"eval.track_train={TRACK_TRAIN}",
                              "eval.final_splits=[valid]", *CONDITIONS[name][1], *overrides])


def read_evals(cfg: Config) -> list[dict[str, float]]:
    """The run's evaluation log (eval_log.csv), as numbers; [] if it has not started."""
    path = resolve_paths(cfg.paths, create=False).results / cfg.run_name / "eval_log.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items() if k in ("step", "acc", "lm_loss", "train_acc", "train_lm_loss")
                 and v not in ("", None)} for row in csv.DictReader(f)]


def summary(name: str, steps: int = STEPS, overrides: list[str] = ()) -> str:
    """One condition: valid and train accuracy at the best valid step and at the end, the
    step of the lowest valid loss, and the first step with valid accuracy >= 50%."""
    cfg = run_config(name, steps, overrides)
    rows = read_evals(cfg)
    what = CONDITIONS[name][0]
    if not rows:
        return f"  {name:17s} not run ({what})"
    best = max(rows, key=lambda r: r["acc"])
    last = rows[-1]
    low = min(rows, key=lambda r: r["lm_loss"])
    escape = next((int(r["step"]) for r in rows if r["acc"] >= 0.5), None)
    done = "" if last["step"] >= steps else f" [running: step {int(last['step'])}]"

    def pair(r: dict[str, float]) -> str:
        train = f"{100 * r['train_acc']:5.1f}" if "train_acc" in r else "   - "
        return f"{100 * r['acc']:5.1f} / {train}"

    return (f"  {name:17s} best {pair(best)} @ {int(best['step']):5d} | end {pair(last)} | "
            f"valid loss lowest @ {int(low['step']):5d} ({low['lm_loss']:.2f}, end {last['lm_loss']:.2f}) | "
            f"valid >= 50% from {escape if escape is not None else '-'}{done}   ({what})")


def report(names: list[str], steps: int = STEPS, overrides: list[str] = ()) -> str:
    head = (f"T1 diagnosis: A5, seed {SEED}, lr 1e-3, up to {steps} steps, patience off. "
            f"Accuracy in %, valid / train (first {TRACK_TRAIN} training problems); chance 25.")
    return "\n".join([head, *(summary(n, steps, overrides) for n in names)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("plan", "run", "report"))
    parser.add_argument("--only", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides for every run")
    args = parser.parse_args(argv)
    if args.action == "report":
        text = report(args.only, args.steps, args.set)
        out = resolve_paths(run_config(args.only[0], args.steps, args.set).paths, create=False).results
        out.mkdir(parents=True, exist_ok=True)
        (out / "diagnosis_t1.txt").write_text(text + "\n", encoding="utf-8")
        print(text + f"\nsaved: {out / 'diagnosis_t1.txt'}", flush=True)
        return 0
    for i, name in enumerate(args.only, 1):
        cfg = run_config(name, args.steps, args.set)
        print(f"[{i}/{len(args.only)}] {cfg.run_name}: {CONDITIONS[name][0]}", flush=True)
        if args.action == "run":
            from qair.train import train          # local: plan and report need no training code
            train(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
