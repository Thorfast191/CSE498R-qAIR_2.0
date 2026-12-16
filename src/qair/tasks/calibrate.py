"""A5 calibration of the Stage B tasks (CLAUDE.md section 7, amendment A-5).

    python -m qair.tasks.calibrate plan   [--task t1 t3] [--set key=value ...]   # print the runs
    python -m qair.tasks.calibrate run    [--task t1 t3] [--set key=value ...]   # train them in turn
    python -m qair.tasks.calibrate report [--task t1 t3] [--set key=value ...]   # check the criteria

The runs: A5 at the calibration cell (T1: N = 2k; T3: N = 8k), lr in {3e-4, 1e-3}, seeds
900-902, evaluated at the end on valid only (the test sets stay unseen). `run` trains them
one after the other in this process; re-running it resumes an interrupted run and skips
finished ones. `--set` passes the same overrides to every run, e.g. a re-calibration in
the blocked layout (`--set data.layout=blocked`) or with extra facts
(`--set data.task_knobs={n_extra: 6}`).

The report (means over the 3 seeds, valid split):
  - the lr: per task, the one with the higher mean accuracy;
  - T3 at that lr: (1) chance + 20 <= accuracy <= 90%; (2) at each d >= 1, accuracy at
    least 10 points above the best single heuristic at that d, as measured on the same
    valid problems. At d = 0, "positive evidence only" is the full solution, so (2) does
    not apply there. Then the next step that A-5 prescribes.
  - T1 at that lr: the target is accuracy below 90% at N = 2k (else the knob P goes up, up
    to 64, or T1 is reported as a ceiling control); the heuristics are shown for reference.
  - the seed-to-seed SD (T3: above 3 points raises the main runs to 10 seeds).
`report` also saves its text next to the runs, as results/calibration_report_<tasks>_<settings>.txt
under the run root (QAIR_ROOT), so a Drive run group keeps it (`report_path`).
Nothing here changes a task: the decision is reviewed, then recorded in CLAUDE.md and
`qair.tasks.frozen`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qair.config import Config, load_config
from qair.paths import resolve_paths
from qair.tasks import get_task
from qair.tasks.core import by_stratum
from qair.tasks.frozen import CALIBRATION_SEEDS

REPO = Path(__file__).resolve().parents[3]
EXPERIMENTS = REPO / "configs" / "experiments" / "stage_b"
CELLS = {"t1": 2000, "t3": 8000}     # N at the calibration cell
LRS = (3e-4, 1e-3)
MARGIN_OVER_CHANCE = 0.20
CEILING = 0.90
MARGIN_OVER_HEURISTIC = 0.10
SD_FOR_TEN_SEEDS = 0.03


def run_config(task: str, lr: float, seed: int, overrides: list[str] = ()) -> Config:
    """The config of one calibration run."""
    return load_config(EXPERIMENTS / f"A5_{task}.yaml",
                       [f"data.train_subset={CELLS[task]}", f"train.lr={lr}", f"seed={seed}",
                        "eval.final_splits=[valid]", *overrides])


def plan(tasks: list[str], overrides: list[str]) -> list[Config]:
    return [run_config(task, lr, seed, overrides) for task in tasks for lr in LRS for seed in CALIBRATION_SEEDS]


def command(cfg: Config, task: str, overrides: list[str]) -> str:
    extra = " ".join(f"'{o}'" if " " in o else o for o in overrides)
    return (f"python -m qair.train configs/experiments/stage_b/A5_{task}.yaml data.train_subset={CELLS[task]} "
            f"train.lr={cfg.train.lr:g} seed={cfg.seed} eval.final_splits=[valid] {extra}").rstrip()


def report_path(tasks: list[str], overrides: list[str]) -> Path:
    """Where `report` saves its text: results/ under the run root (QAIR_ROOT), one file per
    (tasks, settings), "default" or a hash of the --set overrides (they are in the text)."""
    tag = hashlib.sha1(" ".join(overrides).encode()).hexdigest()[:6] if overrides else "default"
    results = resolve_paths(run_config(tasks[0], LRS[0], CALIBRATION_SEEDS[0], overrides).paths, create=False).results
    return results / f"calibration_report_{'_'.join(tasks)}_{tag}.txt"


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
@dataclass
class LrResult:
    lr: float
    runs: list[dict[str, Any]]           # final.json records (valid metrics), one per finished seed
    missing: list[str]                   # run names not finished

    def accs(self) -> list[float]:
        return [r["metrics"]["valid"]["acc"] for r in self.runs]

    def mean(self) -> float:
        return statistics.mean(self.accs())

    def sd(self) -> float:
        return statistics.stdev(self.accs()) if len(self.runs) > 1 else float("nan")

    def stratum_means(self) -> dict[str, float]:
        strata = self.runs[0]["metrics"]["valid"]["by_stratum"]
        return {s: statistics.mean(r["metrics"]["valid"]["by_stratum"][s] for r in self.runs) for s in strata}


def heuristic_table(cfg: Config) -> dict[str, dict[str, float]]:
    """Accuracy of each of the task's heuristics per stratum on the valid problems the runs
    were evaluated on (heuristic -> stratum -> accuracy)."""
    from qair.tasks.data import suite_for          # local: builds the suite (about 2 s)
    task = get_task(cfg.data.name)
    table: dict[str, dict[str, float]] = {}
    for stratum, problems in by_stratum(suite_for(cfg)[0].splits["valid"]).items():
        scores = [task.heuristics(p) for p in problems]
        for name in scores[0]:
            table.setdefault(name, {})[str(stratum)] = statistics.mean(s[name] for s in scores)
    return table


def collect(task: str, overrides: list[str]) -> list[LrResult]:
    out = []
    for lr in LRS:
        runs, missing = [], []
        for seed in CALIBRATION_SEEDS:
            cfg = run_config(task, lr, seed, overrides)
            final = resolve_paths(cfg.paths, create=False).results / cfg.run_name / "final.json"
            if final.exists():
                runs.append(json.loads(final.read_text(encoding="utf-8")))
            else:
                missing.append(cfg.run_name)
        out.append(LrResult(lr, runs, missing))
    return out


def report(task: str, overrides: list[str]) -> tuple[str, bool | None]:
    """The calibration report of one task, and its verdict (None if runs are missing)."""
    results = collect(task, overrides)
    module = get_task(task)
    k = run_config(task, LRS[0], CALIBRATION_SEEDS[0], overrides)
    lines = [f"Calibration: {task} (version {module.version}), A5 at N = {CELLS[task]}, seeds "
             f"{CALIBRATION_SEEDS}, settings {overrides or 'default'}"]
    for r in results:
        if r.runs:
            per = " ".join(f"{s}:{100 * a:.1f}" for s, a in r.stratum_means().items())
            seeds = " / ".join(f"{100 * a:.1f}" for a in r.accs())
            lines.append(f"  lr {r.lr:g}: valid acc {100 * r.mean():.1f}% (seeds {seeds}; SD {100 * r.sd():.1f}) "
                         f"| by stratum {per} | best steps {[x['best']['step'] for x in r.runs]}")
        for name in r.missing:
            lines.append(f"  lr {r.lr:g}: not finished: {name}")
    if any(r.missing for r in results):
        return "\n".join(lines + ["  -> incomplete: finish every run first"]), None
    prints = {x["task"]["fingerprint"] for r in results for x in r.runs}
    gpus = {x["env"].get("gpu") or "cpu" for r in results for x in r.runs}
    lines.append(f"  suite fingerprint {', '.join(sorted(prints))}; device {', '.join(sorted(gpus))}")
    if len(prints) != 1:
        return "\n".join(lines + ["  -> INVALID: the runs saw different suites"]), False

    chosen = max(results, key=lambda r: r.mean())
    acc, per = chosen.mean(), chosen.stratum_means()
    table = heuristic_table(k)
    lines.append(f"  chosen lr {chosen.lr:g} (higher mean valid accuracy)")
    lines.append("  heuristics on the same valid problems, by stratum:")
    for name, row in table.items():
        lines.append(f"    {name:42s} " + " ".join(f"{s}:{100 * a:5.1f}" for s, a in row.items()))
    chance = statistics.mean(table["random"].values())
    if task == "t3":
        ok1 = chance + MARGIN_OVER_CHANCE <= acc <= CEILING
        lines.append(f"  (1) accuracy {100 * acc:.1f}% in [{100 * (chance + MARGIN_OVER_CHANCE):.1f}, "
                     f"{100 * CEILING:.0f}]%: {'yes' if ok1 else 'NO'}")
        ok2 = True
        for s, a in per.items():
            if int(s) < 1:
                continue
            best_name = max(table, key=lambda n: table[n][s])
            need = table[best_name][s] + MARGIN_OVER_HEURISTIC
            ok = a >= need
            ok2 &= ok
            lines.append(f"  (2) d = {s}: {100 * a:.1f}% >= best heuristic ({best_name}, "
                         f"{100 * table[best_name][s]:.1f}%) + 10 = {100 * need:.1f}%: {'yes' if ok else 'NO'}")
        passed = ok1 and ok2
        if passed:
            nxt = "PASS: review, then freeze (CLAUDE.md section 7 and qair.tasks.frozen)"
        elif acc > CEILING:
            nxt = "FAIL (above 90%): per A-5, raise the extra facts m over {6, 12, 18} and calibrate again"
        elif k.data.layout != "blocked":
            nxt = "FAIL (too low or shortcut-level): per A-5, re-audit and calibrate again in the blocked layout"
        else:
            nxt = "FAIL in the blocked layout: per A-5, stop and report before any Q1 run on T3"
        sd = chosen.sd()
        lines.append(f"  seed SD {100 * sd:.1f} points: main T3 runs use "
                     f"{'10 seeds (SD > 3)' if sd > SD_FOR_TEN_SEEDS else '5 seeds'}")
    else:
        passed = acc < CEILING
        nxt = ("PASS (below 90% at N = 2k): review, then freeze" if passed else
               "ABOVE 90%: per section 7, raise P (data.task_knobs.strata, up to 64), or report T1 as a "
               "ceiling control")
        lines.append(f"  accuracy {100 * acc:.1f}% < 90%: {'yes' if passed else 'NO'}")
    return "\n".join(lines + [f"  -> {nxt}"]), passed


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    out.add_argument("action", choices=("plan", "run", "report"))
    out.add_argument("--task", nargs="+", default=list(CELLS), choices=list(CELLS))
    out.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides for every run")
    return out


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.action == "report":
        from qair.utils.ckpt import git_info      # local: plan and run need no git call
        settings = ("--set " + " ".join(shlex.quote(o) for o in args.set)) if args.set else ""
        git = git_info()
        texts = [f"qAIR calibration report, {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC, "
                 f"code {git['commit'][:7]}{' (with local edits)' if git['dirty'] else ''}\n"
                 f"  python -m qair.tasks.calibrate report --task {' '.join(args.task)} {settings}".rstrip()]
        verdicts = []
        for task in args.task:
            text, verdict = report(task, args.set)
            print(text + "\n", flush=True)
            texts.append(text)
            verdicts.append(verdict)
        out = report_path(args.task, args.set)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n\n".join(texts) + "\n", encoding="utf-8")
        print(f"saved: {out}", flush=True)
        return 0 if all(v is True for v in verdicts) else 1
    configs = plan(args.task, args.set)
    for i, cfg in enumerate(configs, 1):
        print(f"[{i}/{len(configs)}] {cfg.run_name}\n  {command(cfg, cfg.data.name, args.set)}", flush=True)
        if args.action == "run":
            from qair.train import train          # local: plan and report need no torch training code
            train(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
