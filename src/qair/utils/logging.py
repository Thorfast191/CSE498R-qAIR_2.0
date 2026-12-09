"""Run logs: resume-safe CSV files, the runs.jsonl ledger, and timing summaries.

Per run, in `results/<run_name>/`:
    train_log.csv          every `log_every` steps: loss, lr, gradient norm, throughput
    eval_log.csv           every evaluation: accuracy, losses, forced-ending rate
    epoch_log.csv          every epoch: train/eval seconds, throughput, run-time estimates
    predictions_<split>.csv one row per evaluated example
    final.json             the record that is also appended to results/runs.jsonl
"""
from __future__ import annotations

import csv
import json
import os
import statistics
from pathlib import Path
from typing import Any, Iterable, Sequence


class CsvLogger:
    """Append rows to a CSV file; on resume, first drop rows newer than the checkpoint.

    Without this, steps that were logged after the last checkpoint (and are then trained
    again after resuming) would appear twice.
    """

    def __init__(self, path: Path, fields: Sequence[str], key: str = "step",
                 resume_from: float | None = None) -> None:
        self.path, self.fields = path, list(fields)
        path.parent.mkdir(parents=True, exist_ok=True)
        if resume_from is not None and path.exists():
            kept = [row for row in read_csv(path) if float(row[key]) <= resume_from]
            self._rewrite(kept)
        else:  # fresh run: replace any log left by an attempt that never checkpointed
            self._rewrite([])

    def _rewrite(self, rows: list[dict[str, str]]) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, self.path)

    def log(self, **row: Any) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow({k: _fmt(row.get(k)) for k in self.fields})


def _fmt(value: Any) -> Any:
    """Floats are written with `repr`, which round-trips exactly (the resume test relies on it)."""
    return repr(value) if isinstance(value, float) else ("" if value is None else value)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: Sequence[str]) -> None:
    """Write a whole CSV atomically (used for prediction files)."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows({k: _fmt(r.get(k)) for k in fields} for r in rows)
    os.replace(tmp, path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON line and flush it to disk (Drive may be unmounted at any moment)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def epoch_timing(epoch_log: Path) -> dict[str, float] | None:
    """Median seconds per epoch (train, eval, total) and tokens/s from an epoch_log.csv.

    Epochs that were split across sessions (`resumed=True`) are left out when complete
    ones exist, because their wall time is only partial.
    """
    if not epoch_log.exists():
        return None
    rows = read_csv(epoch_log)
    rows = [r for r in rows if r["resumed"] != "True"] or rows
    if not rows:
        return None
    med = lambda key: statistics.median(float(r[key]) for r in rows)  # noqa: E731
    train, evals = med("train_s"), med("eval_s")
    return {"epochs_measured": len(rows), "train_s": train, "eval_s": evals,
            "epoch_s": statistics.median(float(r["train_s"]) + float(r["eval_s"]) for r in rows),
            "tokens_per_s": med("tokens_per_s")}


def format_minutes(minutes: float) -> str:
    """"42.0 min", or "3.4 h (205 min)" from two hours on (long runs span sessions)."""
    return f"{minutes:.1f} min" if minutes < 120 else f"{minutes / 60:.1f} h ({minutes:.0f} min)"


def timing_summary(epoch_log: Path, max_epochs: int) -> str:
    """Human-readable time per epoch and the wall-time estimate of the run's `max_epochs`."""
    timing = epoch_timing(epoch_log)
    if timing is None:
        return "no completed epochs yet"
    per = timing["epoch_s"]
    return (f"time per epoch (median of {timing['epochs_measured']}): {per:.2f} s "
            f"= train {timing['train_s']:.2f} s + eval {timing['eval_s']:.2f} s, "
            f"{timing['tokens_per_s']:,.0f} tokens/s\n"
            f"wall-time estimate: {format_minutes(per * max_epochs / 60)} for this run's {max_epochs} "
            f"epochs (less if early stopping triggers)")
