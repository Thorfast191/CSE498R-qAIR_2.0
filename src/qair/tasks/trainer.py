"""The Stage B trainer: `qair.train.Trainer` on a synthetic task (CLAUDE.md section 7).

    python -m qair.train configs/experiments/stage_b/A5_t3.yaml seed=900 train.lr=1e-3

Everything that makes a run reproducible and resumable (optimizer, AMP, checkpoints, RNG
state, early stopping, the session limits) is the shared trainer's. Only the data, the
evaluation and the records differ:
  - data: the task's suite (`qair.tasks.data`), N = `data.train_subset`, re-laid out every
    epoch as a pure function of (seed, epoch, example);
  - evaluation every `train.eval_every` steps on valid with the K-candidate restricted
    collapse; best.pt on (valid accuracy, then lower LM loss); patience in evaluations;
  - at the end, best.pt is evaluated once on `eval.final_splits` (valid, test, ood; the
    calibration runs use valid only), with one prediction CSV per split (one row per
    problem: what the paired bootstrap of the analysis resamples);
  - the run record adds the task, its generator version, knobs and suite fingerprint.
"""
from __future__ import annotations

from typing import Any

import torch

from qair.tasks import frozen
from qair.tasks.core import VOCAB_SIZE
from qair.tasks.data import (PREDICTION_FIELDS, SynthData, SynthDataset, SynthEval, build_synth_data,
                             evaluate_synth, format_synth, suite_for)
from qair.train import Trainer
from qair.utils.logging import CsvLogger, write_csv

EVAL_FIELDS = ("step", "epoch", "split", "acc", "acc_dose", "lm_loss", "nll_k", "by_stratum", "best_acc",
               "bad_evals", "eval_s", "train_acc", "train_lm_loss")


class SynthTrainer(Trainer):
    """`Trainer` with the Stage B data, evaluation and records."""

    eval_fields = EVAL_FIELDS
    data: SynthData

    def build_data(self) -> SynthData:
        frozen.check(self.cfg, suite_for(self.cfg)[1])   # no main run (and no Q1 run) before the freeze
        return build_synth_data(self.cfg)

    def vocab_size(self) -> int:
        return VOCAB_SIZE

    def collate_items(self, dataset: SynthDataset, items: list[Any]) -> dict[str, torch.Tensor]:
        return dataset.collate(items)

    def run_eval(self, dataset: SynthDataset) -> SynthEval:
        return evaluate_synth(self.model, dataset, self.device, batch_size=max(self.cfg.eval.batch_size, 256),
                              amp=self.amp)

    def train_probe(self) -> SynthEval | None:
        """With `eval.track_train` = n: the first n training problems (stored layout),
        evaluated like valid, so memorisation shows next to the valid accuracy."""
        n = self.cfg.eval.track_train
        if not n:
            return None
        fixed = self.data.train_fixed
        probe = SynthDataset(fixed.problems[:n], fixed.fmt, fixed.layout, fixed.query_position)
        return self.run_eval(probe)

    def log_eval(self, eval_log: CsvLogger, m: dict[str, Any]) -> None:
        probe = self.train_probe()
        tm = probe.metrics if probe else {}
        eval_log.log(step=self.step, epoch=self.epoch, split=self.cfg.train.eval_split, acc=m["acc"],
                     acc_dose=m.get("acc_dose"), lm_loss=m["lm_loss"], nll_k=m["nll_k"],
                     by_stratum=" ".join(f"{s}:{a:.4f}" for s, a in m["by_stratum"].items()),
                     best_acc=self.best["acc"], bad_evals=self.bad_evals, eval_s=m["eval_s"],
                     train_acc=tm.get("acc"), train_lm_loss=tm.get("lm_loss"))
        t = self.cfg.train
        train = f" | train acc {100 * tm['acc']:.1f}%, lm {tm['lm_loss']:.3f}" if tm else ""
        self.say(f"step {self.step} (epoch {self.epoch}) | " + format_synth(t.eval_split, m) + train
                 + f" | best {100 * self.best['acc']:.1f}% @ step {self.best['step']}, "
                 f"{self.bad_evals}/{t.patience} | {m['eval_s']:.1f} s")

    def epoch_line(self, *args: Any, **kwargs: Any) -> str:
        return ""                       # one line per evaluation instead (log_eval)

    def final_metrics(self, best: dict[str, Any]) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        for name in self.cfg.eval.final_splits:
            result = self.run_eval(self.data.by_name(name))
            write_csv(self.results_dir / f"predictions_{name}.csv", result.rows, PREDICTION_FIELDS)
            metrics[name] = result.metrics
            self.say(format_synth(f"{name} @ best step {best['step']}", result.metrics))
        return metrics

    def extra_record(self) -> dict[str, Any]:
        d, task = self.data, self.data.task
        return {"task": {"name": task.name, "version": task.version, "knobs": d.knobs,
                         "layout": self.cfg.data.layout, "format": self.cfg.data.format,
                         "query_position": self.cfg.data.query_position,
                         "slot_symbols": self.cfg.model.slot_symbols,
                         "fresh_each_epoch": self.cfg.data.fresh_each_epoch,
                         "fingerprint": d.fingerprint, "removed": d.suite.removed}}

    def run_settings(self) -> dict[str, Any]:
        settings = super().run_settings()
        for key in ("train_hops", "eval_hops", "reshuffle_each_epoch", "relabel_nodes"):
            settings.pop(key, None)
        t = self.cfg.train
        d = self.cfg.data
        settings.update(max_steps=t.max_steps, eval_every=t.eval_every, layout=d.layout,
                        task_knobs=dict(d.task_knobs), query_position=d.query_position,
                        fresh_each_epoch=d.fresh_each_epoch, slot_symbols=self.cfg.model.slot_symbols)
        return settings

    def data_line(self) -> str:
        cfg, d = self.cfg, self.data
        sizes = ", ".join(f"{s} {len(ds)}" for s, ds in d.splits.items())
        knobs = f", knobs {d.knobs}" if d.knobs else ""
        extra = "".join(f", {text}" for flag, text in (
            (cfg.data.query_position != "separate", f"query at the {cfg.data.query_position}"),
            (cfg.data.format == "slots" and cfg.model.slot_symbols != "separate",
             f"{cfg.model.slot_symbols} slot symbols")) if flag)
        fresh = " (new problems every epoch)" if cfg.data.fresh_each_epoch else ""
        return (f"  task {d.task.name} v{d.task.version} ({cfg.data.format}, {cfg.data.layout} layout{extra}{knobs}, "
                f"suite {d.fingerprint}): train N = {len(d.train)}{fresh}"
                f"{' (re-laid out every epoch)' if cfg.data.reshuffle_each_epoch else ''}, {sizes}; "
                f"eval every {cfg.train.eval_every} steps on {cfg.train.eval_split}")
