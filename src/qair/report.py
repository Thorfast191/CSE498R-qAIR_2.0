"""Print the status, timing and final metrics of one run (read-only; never trains).

    python -m qair.report configs/experiments/B1.yaml [key=value ...]

Use the same arguments as the `python -m qair.train` command of the run.
"""
from __future__ import annotations

import json
import math

from qair.config import Config, cli_config
from qair.eval import format_metrics
from qair.paths import Paths, resolve_paths
from qair.utils.ckpt import load_latest
from qair.utils.logging import timing_summary


def describe_run(cfg: Config, paths: Paths) -> str:
    """Status line, timing summary and (if finished) the final metrics of `cfg`'s run."""
    run_dir, results = paths.run_dir(cfg.run_name), paths.results / cfg.run_name
    lines = [f"run {cfg.run_name}"]
    state = load_latest(run_dir)
    if state is None:
        return "\n".join(lines + ["  not started (no checkpoint)"])
    best, t = state["best"], cfg.train
    budget_epochs = t.max_epochs
    if t.max_steps is not None and state["epoch"] > 0:      # Stage B: a step budget
        budget_epochs = min(t.max_epochs, math.ceil(t.max_steps * state["epoch"] / state["step"]))
    progress = (f"step {state['step']}/{t.max_steps}" if t.max_steps is not None
                else f"step {state['step']}, epoch {state['epoch']}/{t.max_epochs}")
    lines.append(f"  status {state['status']}{' (finished)' if state['finished'] else ''}: "
                 f"{progress}, best {t.eval_split} acc {best['acc']:.4f} at epoch {best['epoch']} "
                 f"(step {best['step']})")
    lines.append("  " + timing_summary(results / "epoch_log.csv", budget_epochs).replace("\n", "\n  "))
    final = results / "final.json"
    if state["finished"] and final.exists():
        record = json.loads(final.read_text(encoding="utf-8"))
        lines.append(f"  {record['params_real']:,} real parameters; git {record['git']['commit'][:8]}"
                     f"{' (dirty)' if record['git']['dirty'] else ''}")
        if "task" in record:                      # Stage B run (qair.tasks.trainer)
            from qair.tasks.data import format_synth
            lines += [format_synth(split, m) for split, m in record["metrics"].items()]
        else:
            lines += [format_metrics(split, m) for split, m in record["metrics"].items()]
    lines.append(f"  files: {results}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Print the report of the run named by the given config and overrides."""
    cfg = cli_config(argv, description=main.__doc__, require_file=True)
    print(describe_run(cfg, resolve_paths(cfg.paths, create=False)))


if __name__ == "__main__":
    main()
