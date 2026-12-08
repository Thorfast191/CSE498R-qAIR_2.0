"""Training loop with exact checkpoint/resume (CLAUDE.md sections 7 and 8).

    python -m qair.train configs/experiments/B1.yaml [key=value ...]

What one run does:
  1. Resolve the config and the run name (settings + config hash + seed). If
     `checkpoints/<run_name>/last.pt` exists, resume from it; if the run already finished,
     print its final metrics and exit. So re-running the same command after a Colab
     disconnect continues the same run.
  2. Train with AdamW (decay on weight matrices and embeddings only), a linear warmup then
     cosine decay to `min_lr_ratio * lr`, gradient clipping and, on CUDA, fp16 autocast with
     a GradScaler. The effective batch is `batch_size` for every model; a smaller
     `micro_batch_size` accumulates gradients, with the loss normalised by the number of
     supervised tokens in the whole effective batch, so accumulation is exact.
  3. Evaluate on the validation split once per epoch (or every `eval_every` steps) with the
     restricted two-candidate collapse. Keep best.pt on (accuracy, then lower LM loss).
     Stop early after `patience` evaluations without improvement.
  4. Load best.pt, evaluate the validation and test splits once (with shot sampling),
     write prediction CSVs and final.json, and append one line to results/runs.jsonl.

Data order is a pure function of (seed, epoch), and the learning rate a pure function of
the global step, so a resumed run replays exactly what an uninterrupted run would do.
"""
from __future__ import annotations

import contextlib
import json
import math
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterator

import torch
from torch import nn

from qair.config import (Config, cli_config, config_hash, config_to_dict, save_config,
                         unused_model_settings)
from qair.data.dataset import IGNORE_INDEX, ProsQADataset, collate, stratified_subset
from qair.data.preprocess import load_or_build
from qair.data.tokenizer import WordTokenizer
from qair.eval import PREDICTION_FIELDS, evaluate, format_metrics, strip_nan
from qair.models.registry import build_model
from qair.paths import Paths, resolve_paths
from qair.utils.ckpt import (capture_rng, env_info, git_info, load_checkpoint, load_latest,
                             restore_rng, save_checkpoint)
from qair.utils.logging import CsvLogger, append_jsonl, epoch_timing, timing_summary, write_csv
from qair.utils.params import count_real_params
from qair.utils.seed import set_seed

FULL_RUN_EPOCHS = 50  # the epoch budget of a real run, used for the time estimate
TRAIN_FIELDS = ("step", "epoch", "loss", "lr", "grad_norm", "scale", "tokens", "tokens_per_s", "elapsed_s")
EVAL_FIELDS = ("step", "epoch", "split", "acc", "nll2", "lm_loss", "exact_match", "forced_end_rate",
               "best_acc", "bad_evals", "eval_s")
EPOCH_FIELDS = ("epoch", "step", "train_s", "eval_s", "tokens", "padded_tokens", "tokens_per_s",
                "loss", "eval_acc", "est_run_min", "est_full_min", "resumed")
STOP_STATUSES = ("completed", "early_stopped", "target_reached")


def pick_device() -> torch.device:
    """CUDA if available, else CPU. Never MPS (patchy complex-number support)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
@dataclass
class Datasets:
    tokenizer: WordTokenizer
    train: ProsQADataset
    valid: ProsQADataset
    test: ProsQADataset

    def by_name(self, split: str) -> ProsQADataset:
        """"train" means the training (sub)set actually trained on."""
        return {"train": self.train, "valid": self.valid, "test": self.test}[split]


def build_datasets(cfg: Config, paths: Paths) -> Datasets:
    """Load (or build) the shared cache and lay out the three splits in `cfg.data.fmt`."""
    cache = load_or_build(cfg, paths).cache
    tok = WordTokenizer(cache["vocab"])
    train = stratified_subset(cache["splits"]["train"], cfg.data.train_subset)
    make = lambda records: ProsQADataset(records, tok, cfg.data.fmt, cfg.model.max_len)  # noqa: E731
    return Datasets(tok, make(train), make(cache["splits"]["valid"]), make(cache["splits"]["test"]))


def epoch_order(seed: int, epoch: int, n: int) -> list[int]:
    """The shuffled example order of one epoch: a pure function of (seed, epoch)."""
    generator = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
    return torch.randperm(n, generator=generator).tolist()


def epoch_batches(seed: int, epoch: int, n: int, batch_size: int) -> list[list[int]]:
    """Effective batches of one epoch (the last one may be smaller)."""
    order = epoch_order(seed, epoch, n)
    return [order[i: i + batch_size] for i in range(0, n, batch_size)]


def micro_batches(dataset: ProsQADataset, index: list[int], micro: int) -> Iterator[dict[str, torch.Tensor]]:
    for i in range(0, len(index), micro):
        yield collate([dataset[j] for j in index[i: i + micro]], dataset.tokenizer.pad_id)


# --------------------------------------------------------------------------------------
# Optimisation
# --------------------------------------------------------------------------------------
def param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Weight decay on weight matrices and embeddings (ndim >= 2) only; none on biases,
    LayerNorm parameters or per-head temperatures."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    other = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": other, "weight_decay": 0.0}]


def lr_at(step: int, base_lr: float, warmup: int, total: int, min_ratio: float) -> float:
    """Linear warmup over `warmup` steps, then cosine decay to `min_ratio * base_lr` at
    `total` steps (and flat after). `step` counts optimizer updates from 0."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def is_better(acc: float, loss: float, best_acc: float, best_loss: float) -> bool:
    """Higher accuracy wins; equal accuracy is broken by lower LM loss."""
    return acc > best_acc or (acc == best_acc and loss < best_loss)


# --------------------------------------------------------------------------------------
# The trainer
# --------------------------------------------------------------------------------------
class Trainer:
    """Holds the state of one run; `run()` trains (or resumes) and finishes it."""

    def __init__(self, cfg: Config, paths: Paths | None = None, quiet: bool = False) -> None:
        self.cfg, self.quiet = cfg, quiet
        self.paths = paths or resolve_paths(cfg.paths)
        self.run_name, self.hash = cfg.run_name, config_hash(cfg)
        self.run_dir = self.paths.run_dir(self.run_name)
        self.results_dir = self.paths.results / self.run_name
        self.device = pick_device()
        t = cfg.train
        self.amp = t.amp and self.device.type == "cuda"
        self.micro = t.micro_batch_size or t.batch_size

        set_seed(cfg.seed)
        self.data = build_datasets(cfg, self.paths)
        self.model = build_model(cfg.model, len(self.data.tokenizer.itos)).to(self.device)
        self.optimizer = torch.optim.AdamW(param_groups(self.model, t.weight_decay), lr=t.lr,
                                           betas=tuple(t.betas))
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)
        self.eval_ds = self.data.by_name(t.eval_split)
        self.steps_per_epoch = math.ceil(len(self.data.train) / t.batch_size)
        self.total_steps = t.max_epochs * self.steps_per_epoch

        # Progress state (everything here goes into last.pt).
        self.step = self.epoch = self.batch_in_epoch = 0
        self.best = {"acc": -1.0, "loss": math.inf, "step": -1, "epoch": -1}
        self.bad_evals = 0
        self.status = "running"
        self.finished = False
        self.train_seconds = 0.0
        self.resumed_step: int | None = None

    # ---- logging helpers --------------------------------------------------------------
    def say(self, text: str) -> None:
        if not self.quiet:
            print(text, flush=True)

    def autocast(self):
        return (torch.autocast(device_type="cuda", dtype=torch.float16) if self.amp
                else contextlib.nullcontext())

    # ---- checkpoints ------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(), "rng": capture_rng(),
            "step": self.step, "epoch": self.epoch, "batch_in_epoch": self.batch_in_epoch,
            "best": dict(self.best), "bad_evals": self.bad_evals, "status": self.status,
            "finished": self.finished, "train_seconds": self.train_seconds,
            "config": config_to_dict(self.cfg), "config_hash": self.hash, "git": git_info(),
        }

    def save_last(self) -> None:
        save_checkpoint(self.state(), self.run_dir / "last.pt", keep_previous=True)

    def save_best(self, metrics: dict[str, Any]) -> None:
        save_checkpoint({"model": self.model.state_dict(), "step": self.step, "epoch": self.epoch,
                         "metrics": strip_nan({k: v for k, v in metrics.items() if not k.startswith("by_")}),
                         "config": config_to_dict(self.cfg), "config_hash": self.hash},
                        self.run_dir / "best.pt")

    def try_resume(self) -> bool:
        state = load_latest(self.run_dir)
        if state is None:
            return False
        if state["config_hash"] != self.hash:
            raise RuntimeError(f"{self.run_dir} holds a run with config hash {state['config_hash']}, "
                               f"not {self.hash}; refusing to mix runs")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"])
        self.step, self.epoch, self.batch_in_epoch = state["step"], state["epoch"], state["batch_in_epoch"]
        self.best, self.bad_evals = dict(state["best"]), state["bad_evals"]
        self.status, self.finished = state["status"], state["finished"]
        self.train_seconds = state["train_seconds"]
        self.resumed_step = self.step
        return True

    # ---- one optimisation step --------------------------------------------------------
    def train_step(self, index: list[int]) -> dict[str, float]:
        """One update on the effective batch `index`, accumulating over micro-batches."""
        t = self.cfg.train
        lr = lr_at(self.step, t.lr, t.warmup_steps, self.total_steps, t.min_lr_ratio)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        batches = list(micro_batches(self.data.train, index, self.micro))
        n_tokens = sum(int((b["labels"] != IGNORE_INDEX).sum()) for b in batches)
        self.optimizer.zero_grad(set_to_none=True)
        loss_total, real_tokens, padded_tokens = 0.0, 0, 0
        for b in batches:
            ids, labels = b["input_ids"].to(self.device), b["labels"].to(self.device)
            with self.autocast():
                _, loss_sum = self.model(ids, labels, reduction="sum")
            loss = loss_sum / n_tokens           # normalised over the whole effective batch
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss {loss.item()} at step {self.step}")
            self.scaler.scale(loss).backward()
            loss_total += loss.item()
            real_tokens += int(b["lengths"].sum())
            padded_tokens += ids.numel()
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.step += 1
        return {"loss": loss_total, "lr": lr, "grad_norm": float(grad_norm),
                "scale": float(self.scaler.get_scale()) if self.amp else 1.0,
                "tokens": real_tokens, "padded_tokens": padded_tokens}

    # ---- evaluation during training ---------------------------------------------------
    def evaluate_now(self, eval_log: CsvLogger) -> dict[str, Any]:
        t0 = time.perf_counter()
        result = evaluate(self.model, self.eval_ds, self.device, batch_size=self.cfg.eval.batch_size,
                          max_cot_tokens=self.cfg.eval.max_cot_tokens, max_len=self.cfg.model.max_len,
                          amp=self.amp)
        m = result.metrics
        if is_better(m["acc"], m["lm_loss"], self.best["acc"], self.best["loss"]):
            self.best = {"acc": m["acc"], "loss": m["lm_loss"], "step": self.step, "epoch": self.epoch}
            self.bad_evals = 0
            self.save_best(m)
        else:
            self.bad_evals += 1
        m["eval_s"] = time.perf_counter() - t0
        eval_log.log(step=self.step, epoch=self.epoch, split=self.cfg.train.eval_split, acc=m["acc"],
                     nll2=m["nll2"], lm_loss=m["lm_loss"], exact_match=m["exact_match"],
                     forced_end_rate=m["forced_end_rate"], best_acc=self.best["acc"],
                     bad_evals=self.bad_evals, eval_s=m["eval_s"])
        return m

    def should_stop(self, acc: float) -> str | None:
        t = self.cfg.train
        if t.target_acc is not None and acc >= t.target_acc:
            return "target_reached"
        if t.patience != "off" and self.bad_evals >= t.patience:
            return "early_stopped"
        return None

    # ---- main loop --------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        """Train (resuming if possible) and finish the run. Returns the final record, or a
        `{"status": "paused", ...}` record if a session limit stopped it early."""
        cfg, t = self.cfg, self.cfg.train
        resumed = self.try_resume()
        if self.finished:
            from qair.report import describe_run  # local: report imports eval, which is fine
            self.say("already finished; nothing to train.\n" + describe_run(self.cfg, self.paths))
            return json.loads((self.results_dir / "final.json").read_text(encoding="utf-8"))
        save_config(cfg, self.run_dir / "config.yaml")
        start = self.resumed_step if resumed else None
        train_log = CsvLogger(self.results_dir / "train_log.csv", TRAIN_FIELDS, resume_from=start)
        eval_log = CsvLogger(self.results_dir / "eval_log.csv", EVAL_FIELDS, resume_from=start)
        epoch_log = CsvLogger(self.results_dir / "epoch_log.csv", EPOCH_FIELDS, key="step", resume_from=start)
        self.say(self.header(resumed))
        if t.wandb:
            warnings.warn("train.wandb=true is not wired up yet (optional, CLAUDE.md section 8); "
                          "logging to CSV files only")

        session_start = time.perf_counter()
        while self.status == "running" and self.epoch < t.max_epochs:
            batches = epoch_batches(cfg.seed, self.epoch, len(self.data.train), t.batch_size)
            partial_epoch = self.batch_in_epoch > 0
            t_epoch, eval_s, tokens, padded, loss_sum, n_steps = time.perf_counter(), 0.0, 0, 0, 0.0, 0
            while self.batch_in_epoch < len(batches):
                info = self.train_step(batches[self.batch_in_epoch])
                self.batch_in_epoch += 1
                tokens, padded = tokens + info["tokens"], padded + info["padded_tokens"]
                loss_sum, n_steps = loss_sum + info["loss"], n_steps + 1
                if self.step % t.log_every == 0 or self.batch_in_epoch == len(batches):
                    elapsed = time.perf_counter() - t_epoch - eval_s
                    train_log.log(step=self.step, epoch=self.epoch, loss=info["loss"], lr=info["lr"],
                                  grad_norm=info["grad_norm"], scale=info["scale"], tokens=info["tokens"],
                                  tokens_per_s=tokens / max(elapsed, 1e-9),
                                  elapsed_s=self.train_seconds + elapsed)
                if t.eval_every and self.step % t.eval_every == 0:
                    t0 = time.perf_counter()
                    m = self.evaluate_now(eval_log)
                    eval_s += time.perf_counter() - t0
                    self.status = self.should_stop(m["acc"]) or self.status
                    if self.status != "running":
                        break
                if t.ckpt_every and self.step % t.ckpt_every == 0:
                    self.save_last()
                if self.session_over(session_start):
                    self.train_seconds += time.perf_counter() - t_epoch - eval_s
                    return self.pause()
            if self.status != "running":
                self.train_seconds += time.perf_counter() - t_epoch - eval_s
                break
            train_s = time.perf_counter() - t_epoch - eval_s
            self.epoch, self.batch_in_epoch = self.epoch + 1, 0
            m = None
            if not t.eval_every:
                t0 = time.perf_counter()
                m = self.evaluate_now(eval_log)
                eval_s += time.perf_counter() - t0
                self.status = self.should_stop(m["acc"]) or self.status
            self.train_seconds += train_s
            if self.status == "running" and self.epoch >= t.max_epochs:
                self.status = "completed"
            per_epoch = train_s + eval_s
            mean_loss = loss_sum / n_steps if n_steps else math.nan  # nan: trained before a pause
            epoch_log.log(epoch=self.epoch, step=self.step, train_s=train_s, eval_s=eval_s, tokens=tokens,
                          padded_tokens=padded, tokens_per_s=tokens / max(train_s, 1e-9),
                          loss=mean_loss, eval_acc=m["acc"] if m else None,
                          est_run_min=per_epoch * t.max_epochs / 60,
                          est_full_min=per_epoch * FULL_RUN_EPOCHS / 60, resumed=partial_epoch)
            self.say(self.epoch_line(train_s, eval_s, tokens, mean_loss, m))
            if not t.ckpt_every and self.status == "running":
                self.save_last()                 # end-of-epoch checkpoint
        if self.status == "running":             # all epochs done
            self.status = "completed"
        self.save_last()                         # records the final status before evaluating
        return self.finish()

    def session_over(self, session_start: float) -> bool:
        t = self.cfg.train
        if t.stop_after_steps is not None and self.step >= t.stop_after_steps:
            return True
        return t.max_minutes is not None and time.perf_counter() - session_start > 60 * t.max_minutes

    def pause(self) -> dict[str, Any]:
        self.save_last()
        self.say(f"session limit reached at step {self.step} (epoch {self.epoch}, batch "
                 f"{self.batch_in_epoch}); checkpoint saved. Re-run the same command to resume.")
        return {"status": "paused", "run_name": self.run_name, "step": self.step}

    # ---- final evaluation -------------------------------------------------------------
    def finish(self) -> dict[str, Any]:
        """Evaluate best.pt once on the eval split and on test; write all final records."""
        cfg = self.cfg
        if not (self.run_dir / "best.pt").exists():  # no evaluation ran (eval_every > all steps)
            self.save_best({})
        best = load_checkpoint(self.run_dir / "best.pt")
        self.model.load_state_dict(best["model"])
        splits = [cfg.train.eval_split, "test"] if cfg.train.eval_split != "test" else ["test"]
        metrics: dict[str, Any] = {}
        for split in splits:
            result = evaluate(self.model, self.data.by_name(split), self.device,
                              batch_size=cfg.eval.batch_size, max_cot_tokens=cfg.eval.max_cot_tokens,
                              max_len=cfg.model.max_len, amp=self.amp, shots=cfg.eval.shots,
                              shot_repeats=cfg.eval.shot_repeats, seed=cfg.seed)
            write_csv(self.results_dir / f"predictions_{split}.csv", result.rows, PREDICTION_FIELDS)
            metrics[split] = strip_nan(result.metrics)
            self.say(format_metrics(f"{split} @ best epoch {best['epoch']}", result.metrics))
        m, t = cfg.model, cfg.train
        settings = {"n_qubits": m.n_qubits, "d_model": m.d_model, "circuit_layers": m.circuit_layers,
                    "think_steps": m.think_steps, "train_subset": cfg.data.train_subset,
                    "train_size": len(self.data.train), "max_epochs": t.max_epochs,
                    "patience": t.patience, "eval_split": t.eval_split}
        for key in unused_model_settings(m):   # as in the run name: only settings the model uses
            del settings[key]
        record = {
            "run_name": self.run_name, "exp_id": cfg.exp_id, "seed": cfg.seed, "config_hash": self.hash,
            "model": m.name, "fmt": cfg.data.fmt, "status": self.status, "settings": settings,
            "params_real": count_real_params(self.model),
            "best": dict(self.best), "steps": self.step, "epochs": self.epoch,
            "train_minutes": self.train_seconds / 60, "metrics": metrics,
            "timing": epoch_timing(self.results_dir / "epoch_log.csv"),
            "git": git_info(), "env": env_info(),
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": config_to_dict(cfg),
        }
        (self.results_dir / "final.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        append_jsonl(self.paths.results / "runs.jsonl", {k: v for k, v in record.items() if k != "config"})
        self.finished = True
        self.save_last()
        self.say(timing_summary(self.results_dir / "epoch_log.csv", t.max_epochs, FULL_RUN_EPOCHS))
        self.say(f"done: {self.status} after {self.epoch} epochs / {self.step} steps; "
                 f"results in {self.results_dir}")
        return record

    # ---- printing ---------------------------------------------------------------------
    def header(self, resumed: bool) -> str:
        cfg, t = self.cfg, self.cfg.train
        what = (f"resuming at step {self.step} (epoch {self.epoch}, batch {self.batch_in_epoch})"
                if resumed else "starting a new run")
        env = env_info()
        return "\n".join([
            f"run {self.run_name}: {what}",
            f"  device {self.device} ({env['gpu'] or 'cpu'}), amp={self.amp}, torch {env['torch']}, "
            f"python {env['python']}",
            f"  model {cfg.model.name}: d_model={cfg.model.d_model} (n_qubits={cfg.model.n_qubits}), "
            f"layers={cfg.model.n_layers}, heads={cfg.model.n_heads}, "
            f"{count_real_params(self.model):,} real parameters",
            f"  data {cfg.data.name}/{cfg.data.fmt}: train {len(self.data.train)} "
            f"(subset={cfg.data.train_subset}), eval on {t.eval_split} ({len(self.eval_ds)})",
            f"  batch {t.batch_size} (micro {self.micro}), {self.steps_per_epoch} steps/epoch, "
            f"max {t.max_epochs} epochs = {self.total_steps} steps, patience {t.patience}",
            f"  checkpoints -> {self.run_dir}",
        ])

    def epoch_line(self, train_s: float, eval_s: float, tokens: int, loss: float,
                   m: dict[str, Any] | None) -> str:
        t = self.cfg.train
        per_epoch = train_s + eval_s
        left = max(t.max_epochs - self.epoch, 0) * per_epoch / 60
        text = (f"epoch {self.epoch}/{t.max_epochs} | step {self.step} | train {train_s:.1f} s "
                f"({tokens / max(train_s, 1e-9):,.0f} tok/s), eval {eval_s:.1f} s | loss {loss:.4f}")
        if m is not None:
            text += (f" | {t.eval_split} acc {m['acc']:.3f} lm {m['lm_loss']:.3f} "
                     f"(best {self.best['acc']:.3f} @ epoch {self.best['epoch']}, "
                     f"{self.bad_evals}/{t.patience})")
        return text + (f" | {per_epoch:.1f} s/epoch -> full {FULL_RUN_EPOCHS}-epoch run "
                       f"~{per_epoch * FULL_RUN_EPOCHS / 60:.1f} min, this run <= {left:.1f} min left")


def train(cfg: Config, paths: Paths | None = None, quiet: bool = False) -> dict[str, Any]:
    """Train (or resume, or report) the run described by `cfg`."""
    return Trainer(cfg, paths, quiet).run()


def main(argv: list[str] | None = None) -> None:
    """Train one run: python -m qair.train EXPERIMENT.yaml [key=value ...]."""
    cfg = cli_config(argv, description=main.__doc__, require_file=True)
    train(cfg)


if __name__ == "__main__":
    main()
