"""Training loop with exact checkpoint/resume (CLAUDE.md sections 7 and 8).

    python -m qair.train configs/experiments/B1.yaml [key=value ...]

What one run does:
  1. Resolve the config and the run name (settings + config hash + seed). If
     `checkpoints/<run_name>/last.pt` exists, resume from it; if the run already finished,
     print its final metrics and exit. So re-running the same command after a Colab
     disconnect continues the same run.
  2. Train with AdamW (decay on weight matrices and embeddings only), an optional linear
     warmup, then either cosine decay to `min_lr_ratio * lr` or a constant lr
     (`train.lr_schedule`), gradient clipping and, on CUDA, fp16 autocast with
     a GradScaler. The effective batch is `batch_size` for every model; a smaller
     `micro_batch_size` accumulates gradients, with the loss normalised by the number of
     supervised tokens in the whole effective batch, so accumulation is exact.
  3. Evaluate on the validation split once per epoch (or every `eval_every` steps) with the
     restricted two-candidate collapse. Keep best.pt on (accuracy, then lower LM loss).
     Stop early after `patience` evaluations without improvement. With `data.train_hops`
     set, only the in-distribution hops of valid are used here.
  4. Load best.pt, evaluate the validation and test splits once (with shot sampling),
     write prediction CSVs and final.json, and append one line to results/runs.jsonl.
     Each split is reported as an in-distribution block (`valid`, `test`) and, if some
     evaluated hops were not trained on, a held-out block (`valid_ood`, `test_ood`).

Data order is a pure function of (seed, epoch), and the learning rate a pure function of
the global step, so a resumed run replays exactly what an uninterrupted run would do.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterator

import torch
from torch import nn

from qair.config import (SYNTH_TASKS, Config, ModelConfig, attention_summary, cli_config, config_hash,
                         config_to_dict, parse_hops, save_config, unused_model_settings)
from qair.data.dataset import (IGNORE_INDEX, ProsQADataset, collate, filter_hops, hops_label, tokenizer_for,
                               split_by_hops, stratified_subset)
from qair.data.preprocess import load_or_build
from qair.data.tokenizer import WordTokenizer
from qair.eval import PREDICTION_FIELDS, EvalResult, evaluate, format_metrics, strip_nan
from qair.layers.circuit import CircuitGate
from qair.layers.quantum_block import InterferenceAttention
from qair.models.quantum_gpt import attention_stats
from qair.models.registry import build_model
from qair.paths import Paths, resolve_paths
from qair.utils.ckpt import (capture_rng, env_info, git_info, load_checkpoint, load_latest,
                             restore_rng, save_checkpoint)
from qair.utils.logging import (CsvLogger, append_jsonl, epoch_timing, format_minutes, timing_summary,
                                write_csv)
from qair.utils.params import count_real_params
from qair.utils.seed import set_seed

# Epoch budget of the original section 7 recipe; only for the `est_full_min` column of
# epoch_log.csv (kept so logs stay comparable across recipes). Printed estimates use the
# run's own max_epochs.
REFERENCE_EPOCHS = 50
TRAIN_FIELDS = ("step", "epoch", "loss", "lr", "grad_norm", "scale", "tokens", "tokens_per_s", "elapsed_s")
EVAL_FIELDS = ("step", "epoch", "split", "acc", "nll2", "lm_loss", "exact_match", "forced_end_rate",
               "acc_rule_wrong", "rule_acc", "best_acc", "bad_evals", "eval_s", "acc_rule_tie",
               "acc_rule_not_right")
DIAG_BATCH = 64   # examples of the eval split used for the per-epoch attention diagnostics
EPOCH_FIELDS = ("epoch", "step", "train_s", "eval_s", "tokens", "padded_tokens", "tokens_per_s",
                "loss", "eval_acc", "est_run_min", "est_full_min", "resumed")
STOP_STATUSES = ("completed", "early_stopped", "target_reached")
DEVICE_ENV = "QAIR_DEVICE"


def pick_device(preference: str | None = None) -> torch.device:
    """Select compute device from `preference` or `QAIR_DEVICE` env var.

    Default (unset / empty or "cuda"): CUDA if available, else CPU (matching CLAUDE.md §3).
    Opt-in values: "cpu", "mps" (warns and falls back to CPU if unavailable), or "auto"
    (CUDA > MPS > CPU).
    """
    pref = (preference if preference is not None else os.environ.get(DEVICE_ENV, "")).strip().lower()
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "mps":
        if mps_ok:
            return torch.device("mps")
        warnings.warn(f"{DEVICE_ENV}='mps' requested, but MPS is unavailable; falling back to CPU")
        return torch.device("cpu")
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if mps_ok:
            return torch.device("mps")
        return torch.device("cpu")
    if pref in ("", "cuda"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unknown device preference {pref!r} (expected '', 'cuda', 'mps', 'cpu', or 'auto')")


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
@dataclass
class Datasets:
    """The splits of one run. `valid` and `test` hold the in-distribution hops (all hops
    unless `data.train_hops` is set); `valid_ood` / `test_ood` hold the evaluated hops that
    were not trained on, or are None when there are none. When the training layouts are
    re-drawn every epoch, `train_fixed` holds the same examples in their fixed layout, so
    evaluating on "train" always sees the same inputs."""

    tokenizer: WordTokenizer
    train: ProsQADataset
    valid: ProsQADataset
    test: ProsQADataset
    valid_ood: ProsQADataset | None = None
    test_ood: ProsQADataset | None = None
    train_fixed: ProsQADataset | None = None

    def by_name(self, name: str) -> ProsQADataset:
        """"train" means the training (sub)set actually trained on, in its fixed layout."""
        dataset = {"train": self.train_fixed or self.train, "valid": self.valid, "test": self.test,
                   "valid_ood": self.valid_ood, "test_ood": self.test_ood}[name]
        if dataset is None:
            raise KeyError(f"no {name!r} block: every evaluated hop count was trained on")
        return dataset

    def blocks(self, split: str) -> list[tuple[str, ProsQADataset]]:
        """The evaluation blocks of a split: itself, plus its held-out-hops block if any."""
        out = [(split, self.by_name(split))]
        held_out = {"valid": self.valid_ood, "test": self.test_ood}.get(split)
        return out + ([(f"{split}_ood", held_out)] if held_out is not None else [])


def build_datasets(cfg: Config, paths: Paths) -> Datasets:
    """Load (or build) the shared cache, apply the hop filters and the training subset,
    and lay out every split in `cfg.data.format` / `cfg.data.fmt`.

    Raises:
        ValueError: if a filter leaves the training set or an in-distribution split empty.
    """
    cache = load_or_build(cfg, paths).cache
    d = cfg.data
    tok = tokenizer_for(cache, d.format)
    train_hops, eval_hops = parse_hops(d.train_hops), parse_hops(d.eval_hops)
    train = filter_hops(cache["splits"]["train"], train_hops)
    if not train:
        raise ValueError(f"data.train_hops={cfg.data.train_hops!r} leaves no training examples")
    train = stratified_subset(train, cfg.data.train_subset)
    def make(records: list[dict], reshuffle: bool = False) -> ProsQADataset:
        return ProsQADataset(records, tok, d.fmt, cfg.model.max_len, d.format, d.relabel_nodes, reshuffle)

    blocks: dict[str, ProsQADataset | None] = {}
    for split in ("valid", "test"):
        in_dist, held_out = split_by_hops(cache["splits"][split], train_hops, eval_hops)
        if not in_dist:
            raise ValueError(f"no {split} examples with hops in both data.train_hops={cfg.data.train_hops!r} "
                             f"and data.eval_hops={cfg.data.eval_hops!r}")
        blocks[split], blocks[f"{split}_ood"] = make(in_dist), (make(held_out) if held_out else None)
    train_fixed = make(train) if d.reshuffle_each_epoch else None
    return Datasets(tok, make(train, d.reshuffle_each_epoch), **blocks, train_fixed=train_fixed)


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
def param_groups(model: nn.Module, weight_decay: float, which: str = "matrices") -> list[dict[str, Any]]:
    """Weight decay on weight matrices and embeddings (ndim >= 2) only, with no decay on
    biases, LayerNorm parameters or per-head temperatures (`which="matrices"`); or on every
    parameter (`which="all"`, as torch's AdamW does by default and Zhu et al.'s code does),
    except `CircuitGate.angles` and `InterferenceAttention.log_sharpness`, which are always
    exempted (periodic rotation angles and log-sharpness should not shrink toward 0).
    `SoftmaxAttention` (`log_temperature`) is left untouched. A tied parameter appears once."""
    if which not in ("matrices", "all"):
        raise ValueError(f"unknown weight-decay parameter set {which!r}")
    no_decay_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, CircuitGate):
            no_decay_ids.add(id(module.angles))
        elif isinstance(module, InterferenceAttention):
            no_decay_ids.add(id(module.log_sharpness))
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if id(p) not in no_decay_ids and (which == "all" or p.ndim >= 2)]
    other = [p for p in params if id(p) in no_decay_ids or (which != "all" and p.ndim < 2)]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": other, "weight_decay": 0.0}]


def lr_at(step: int, base_lr: float, warmup: int, total: int, min_ratio: float,
          schedule: str = "cosine") -> float:
    """Linear warmup over `warmup` steps (none if 0), then either cosine decay to
    `min_ratio * base_lr` at `total` steps (and flat after) or, for `schedule="constant"`,
    `base_lr` throughout. `step` counts optimizer updates from 0."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if schedule == "constant":
        return base_lr
    if schedule != "cosine":
        raise ValueError(f"unknown lr schedule {schedule!r}")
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
        self.data = self.build_data()
        self.model = build_model(cfg.model, self.vocab_size()).to(self.device)
        self.optimizer = torch.optim.AdamW(param_groups(self.model, t.weight_decay, t.weight_decay_params), lr=t.lr,
                                           betas=tuple(t.betas))
        self.scaler = torch.amp.GradScaler("cuda" if self.device.type == "cuda" else "cpu", enabled=self.amp)
        self.eval_ds = self.data.by_name(t.eval_split)
        self.mlp_hidden = mlp_width(self.model)
        diag_items = [self.eval_ds[i] for i in range(min(DIAG_BATCH, len(self.eval_ds)))]
        self.diag_ids = self.collate_items(self.eval_ds, diag_items)["input_ids"].to(self.device)
        self.steps_per_epoch = math.ceil(len(self.data.train) / t.batch_size)
        self.total_steps = t.max_epochs * self.steps_per_epoch
        if t.max_steps is not None:
            self.total_steps = min(self.total_steps, t.max_steps)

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

    # ---- data and evaluation hooks (ProsQA here; the Stage B trainer, qair.tasks.trainer,
    # overrides them) -------------------------------------------------------------------
    eval_fields: tuple[str, ...] = EVAL_FIELDS

    def build_data(self) -> Any:
        return build_datasets(self.cfg, self.paths)

    def vocab_size(self) -> int:
        return len(self.data.tokenizer.itos)

    def collate_items(self, dataset: Any, items: list[Any]) -> dict[str, torch.Tensor]:
        return collate(items, dataset.tokenizer.pad_id)

    def run_eval(self, dataset: Any) -> Any:
        """In-training evaluation of one split; returns an object with `.metrics` holding at
        least `acc` and `lm_loss`."""
        return evaluate(self.model, dataset, self.device, batch_size=self.cfg.eval.batch_size,
                        max_cot_tokens=self.cfg.eval.max_cot_tokens, max_len=self.cfg.model.max_len,
                        amp=self.amp)

    def log_eval(self, eval_log: CsvLogger, m: dict[str, Any]) -> None:
        eval_log.log(step=self.step, epoch=self.epoch, split=self.cfg.train.eval_split, acc=m["acc"],
                     nll2=m["nll2"], lm_loss=m["lm_loss"], exact_match=m["exact_match"],
                     forced_end_rate=m["forced_end_rate"], acc_rule_wrong=m["acc_rule_wrong"],
                     rule_acc=m["rule_acc"], best_acc=self.best["acc"],
                     bad_evals=self.bad_evals, eval_s=m["eval_s"], acc_rule_tie=m["acc_rule_tie"],
                     acc_rule_not_right=m["acc_rule_not_right"])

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
        if state.get("scaler"):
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
        lr = lr_at(self.step, t.lr, t.warmup_steps, self.total_steps, t.min_lr_ratio, t.lr_schedule)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        train = self.data.train
        batches = [self.collate_items(train, [train[j] for j in index[i: i + self.micro]])
                   for i in range(0, len(index), self.micro)]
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
        max_norm = float("inf") if t.grad_clip is None else t.grad_clip   # inf: norm only, no clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.step += 1
        return {"loss": loss_total, "lr": lr, "grad_norm": float(grad_norm),
                "scale": float(self.scaler.get_scale()) if self.amp else 1.0,
                "tokens": real_tokens, "padded_tokens": padded_tokens}

    # ---- evaluation during training ---------------------------------------------------
    def evaluate_now(self, eval_log: CsvLogger) -> dict[str, Any]:
        t0 = time.perf_counter()
        m = self.run_eval(self.eval_ds).metrics
        if is_better(m["acc"], m["lm_loss"], self.best["acc"], self.best["loss"]):
            self.best = {"acc": m["acc"], "loss": m["lm_loss"], "step": self.step, "epoch": self.epoch}
            self.bad_evals = 0
            self.save_best(m)
        else:
            self.bad_evals += 1
        m["eval_s"] = time.perf_counter() - t0
        self.log_eval(eval_log, m)
        return m

    def attention_diagnostics(self) -> dict[str, float]:
        """Per-layer interference-attention diagnostics on a fixed eval batch (empty for
        softmax models). Eval mode, no dropout: no RNG is used, so resuming stays exact."""
        pad_id = getattr(getattr(self.data, "tokenizer", None), "pad_id", 0)
        with self.autocast():
            return attention_stats(self.model, self.diag_ids, pad_id=pad_id)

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
        eval_log = CsvLogger(self.results_dir / "eval_log.csv", self.eval_fields, resume_from=start)
        epoch_log = CsvLogger(self.results_dir / "epoch_log.csv", EPOCH_FIELDS, key="step", resume_from=start)
        diag_fields = list(self.attention_diagnostics())
        diag_log = (CsvLogger(self.results_dir / "attention_log.csv", ["epoch", "step", *diag_fields],
                              key="step", resume_from=start) if diag_fields else None)
        self.say(self.header(resumed))
        if t.wandb:
            warnings.warn("train.wandb=true is not wired up yet (optional, CLAUDE.md section 8); "
                          "logging to CSV files only")

        session_start = time.perf_counter()
        while self.status == "running" and self.epoch < t.max_epochs:
            self.data.train.set_epoch(cfg.seed, self.epoch)   # new layouts if reshuffling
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
                if t.max_steps is not None and self.step >= t.max_steps:
                    self.status = "completed"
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
                          est_full_min=per_epoch * REFERENCE_EPOCHS / 60, resumed=partial_epoch)
            diag = self.attention_diagnostics() if diag_log else {}
            if diag_log:
                diag_log.log(epoch=self.epoch, step=self.step, **diag)
            line = self.epoch_line(train_s, eval_s, tokens, mean_loss, m)
            if line:
                self.say(line + diag_summary(diag))
            if not t.ckpt_every and self.status == "running":
                self.save_last()                 # end-of-epoch checkpoint
        if self.status == "running":             # all epochs done
            self.status = "completed"
        self.save_last()                         # records the final status before evaluating
        return self.finish()

    def budget_epochs(self) -> int:
        """Epochs of the whole budget (max_epochs, or fewer when train.max_steps binds)."""
        return math.ceil(self.total_steps / self.steps_per_epoch)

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
        metrics = self.final_metrics(best)
        record = {
            "run_name": self.run_name, "exp_id": cfg.exp_id, "seed": cfg.seed, "config_hash": self.hash,
            "model": cfg.model.name, "fmt": cfg.data.fmt, "status": self.status, "settings": self.run_settings(),
            "params_real": count_real_params(self.model),
            "best": dict(self.best), "steps": self.step, "epochs": self.epoch,
            "train_minutes": self.train_seconds / 60, "metrics": metrics,
            **self.extra_record(),
            "timing": epoch_timing(self.results_dir / "epoch_log.csv"),
            "git": git_info(), "env": env_info(),
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": config_to_dict(cfg),
        }
        (self.results_dir / "final.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        append_jsonl(self.paths.results / "runs.jsonl", {k: v for k, v in record.items() if k != "config"})
        self.finished = True
        self.save_last()
        self.say(timing_summary(self.results_dir / "epoch_log.csv", self.budget_epochs()))
        self.say(f"done: {self.status} after {self.epoch} epochs / {self.step} steps; "
                 f"results in {self.results_dir}")
        return record

    def final_metrics(self, best: dict[str, Any]) -> dict[str, Any]:
        """Evaluate the loaded best.pt once on the eval split and on test (each with its
        held-out-hops block), writing the prediction CSVs."""
        cfg = self.cfg
        splits = [cfg.train.eval_split, "test"] if cfg.train.eval_split != "test" else ["test"]
        metrics: dict[str, Any] = {}
        for split in splits:
            for name, dataset in self.data.blocks(split):
                result = evaluate_block(self.model, dataset, name, cfg, self.device, self.amp)
                write_csv(self.results_dir / f"predictions_{name}.csv", result.rows, PREDICTION_FIELDS)
                metrics[name] = strip_nan(result.metrics)
                self.say(format_metrics(f"{name} @ best epoch {best['epoch']}", result.metrics))
        return metrics

    def extra_record(self) -> dict[str, Any]:
        """Extra top-level fields of the run record (none for ProsQA)."""
        return {}

    def run_settings(self) -> dict[str, Any]:
        """The settings block of the run record."""
        cfg = self.cfg
        m, t, d = cfg.model, cfg.train, cfg.data
        model_settings = {f.name: getattr(m, f.name) for f in dataclasses.fields(ModelConfig) if f.name != "name"}
        settings = {**model_settings, "d_model": m.d_model, "mlp_hidden": self.mlp_hidden,
                    "train_subset": d.train_subset,
                    "train_hops": d.train_hops, "eval_hops": d.eval_hops,
                    "train_size": len(self.data.train), "lr": t.lr, "lr_schedule": t.lr_schedule,
                    "warmup_steps": t.warmup_steps, "weight_decay": t.weight_decay,
                    "weight_decay_params": t.weight_decay_params, "betas": list(t.betas),
                    "batch_size": t.batch_size, "data_format": d.format,
                    "reshuffle_each_epoch": d.reshuffle_each_epoch, "relabel_nodes": d.relabel_nodes,
                    "max_epochs": t.max_epochs, "patience": t.patience, "eval_split": t.eval_split}
        for key in unused_model_settings(m):   # as in the run name: only settings the model uses
            settings.pop(key, None)
        return settings

    # ---- printing ---------------------------------------------------------------------
    def header(self, resumed: bool) -> str:
        cfg, t = self.cfg, self.cfg.train
        what = (f"resuming at step {self.step} (epoch {self.epoch}, batch {self.batch_in_epoch})"
                if resumed else "starting a new run")
        env = env_info()
        schedule = (f"cosine to {t.min_lr_ratio:g} x lr" if t.lr_schedule == "cosine" else "constant")
        tied = cfg.model.tie_embeddings and "tie_embeddings" not in unused_model_settings(cfg.model)
        budget = f"max {t.max_epochs} epochs = {self.total_steps} steps"
        if t.max_steps is not None:
            budget = f"at most {self.total_steps} steps (train.max_steps={t.max_steps})"
        return "\n".join([
            f"run {self.run_name}: {what}",
            f"  device {self.device} ({env['gpu'] or 'cpu'}), amp={self.amp}, torch {env['torch']}, "
            f"python {env['python']}",
            f"  model {cfg.model.name}: d_model={cfg.model.d_model} (n_qubits={cfg.model.n_qubits}), "
            f"layers={cfg.model.n_layers}, heads={cfg.model.n_heads}, MLP {self.mlp_hidden}, "
            f"dropout={cfg.model.dropout:g}, {cfg.model.activation}{', tied head' if tied else ''}, "
            f"{count_real_params(self.model):,} real parameters",
            f"  {attention_summary(cfg.model)}",
            self.data_line(),
            f"  optimiser AdamW lr {t.lr:g} ({schedule}, warmup {t.warmup_steps} steps), betas "
            f"{tuple(t.betas)}, weight decay {t.weight_decay:g} ({t.weight_decay_params}), "
            f"grad clip {'off' if t.grad_clip is None else f'{t.grad_clip:g}'}",
            f"  batch {t.batch_size} (micro {self.micro}), {self.steps_per_epoch} steps/epoch, "
            f"{budget}, patience {t.patience}",
            f"  checkpoints -> {self.run_dir}",
        ])

    def data_line(self) -> str:
        cfg, t, data = self.cfg, self.cfg.train, self.data
        held_out = (f"; held-out hops {hops_label(data.test_ood.records)} reported separately: "
                    f"valid {len(data.valid_ood or [])}, test {len(data.test_ood)}"
                    if data.test_ood is not None else "")
        layout = "".join([" (re-laid out every epoch)" if cfg.data.reshuffle_each_epoch else "",
                          " (random node ids)" if cfg.data.relabel_nodes else ""])
        return (f"  data {cfg.data.name}/{cfg.data.format}/{cfg.data.fmt}{layout}, vocab {len(data.tokenizer)}: "
                f"train {len(data.train)} (hops "
                f"{hops_label(data.train.records)}, subset={cfg.data.train_subset}), eval on {t.eval_split} "
                f"({len(self.eval_ds)}, hops {hops_label(self.eval_ds.records)}){held_out}")

    def epoch_line(self, train_s: float, eval_s: float, tokens: int, loss: float,
                   m: dict[str, Any] | None) -> str:
        t = self.cfg.train
        per_epoch = train_s + eval_s
        left = max(t.max_epochs - self.epoch, 0) * per_epoch / 60
        text = (f"epoch {self.epoch}/{t.max_epochs} | step {self.step} | train {train_s:.1f} s "
                f"({tokens / max(train_s, 1e-9):,.0f} tok/s), eval {eval_s:.1f} s | loss {loss:.4f}")
        if m is not None:
            rule_wrong = "n/a" if m["acc_rule_wrong"] is None else f"{m['acc_rule_wrong']:.3f}"
            text += (f" | {t.eval_split} acc {m['acc']:.3f} (rule-wrong {rule_wrong}) lm {m['lm_loss']:.3f} "
                     f"(best {self.best['acc']:.3f} @ epoch {self.best['epoch']}, "
                     f"{self.bad_evals}/{t.patience})")
        return text + (f" | {per_epoch:.1f} s/epoch -> {t.max_epochs}-epoch run "
                       f"~{format_minutes(per_epoch * t.max_epochs / 60)}, <= {format_minutes(left)} left")


def mlp_width(model: nn.Module) -> int | None:
    """The MLP hidden width of a skeleton model (resolved, e.g. for A5), or None."""
    blocks = getattr(model, "blocks", None)
    return blocks[0].mlp.fc.out_features if blocks and hasattr(blocks[0], "mlp") else None


def diag_summary(diag: dict[str, float]) -> str:
    """A short suffix for the epoch line: sharpness range and mean attention entropy."""
    if not diag:
        return ""
    lo = min(v for k, v in diag.items() if k.endswith("_beta_min"))
    hi = max(v for k, v in diag.items() if k.endswith("_beta_max"))
    entropy = [v for k, v in diag.items() if k.endswith("_entropy")]
    return f" | beta {lo:.2f}-{hi:.2f}, attn entropy {sum(entropy) / len(entropy):.2f}"


def evaluate_block(model: nn.Module, dataset: ProsQADataset, name: str, cfg: Config,
                   device: torch.device, amp: bool) -> EvalResult:
    """Final evaluation of one block (with shot sampling). Its metrics also record which
    hops it holds and whether they were held out of training."""
    result = evaluate(model, dataset, device, batch_size=cfg.eval.batch_size,
                      max_cot_tokens=cfg.eval.max_cot_tokens, max_len=cfg.model.max_len, amp=amp,
                      shots=cfg.eval.shots, shot_repeats=cfg.eval.shot_repeats, seed=cfg.seed)
    result.metrics.update(hops=hops_label(dataset.records), held_out=name.endswith("_ood"))
    return result


def make_trainer(cfg: Config, paths: Paths | None = None, quiet: bool = False) -> Trainer:
    """The trainer for `cfg`: the Stage B trainer for the synthetic tasks, else ProsQA's."""
    if cfg.data.name in SYNTH_TASKS:
        from qair.tasks.trainer import SynthTrainer   # local: qair.tasks.trainer imports this module
        return SynthTrainer(cfg, paths, quiet)
    return Trainer(cfg, paths, quiet)


def train(cfg: Config, paths: Paths | None = None, quiet: bool = False) -> dict[str, Any]:
    """Train (or resume, or report) the run described by `cfg`."""
    return make_trainer(cfg, paths, quiet).run()


def main(argv: list[str] | None = None) -> None:
    """Train one run: python -m qair.train EXPERIMENT.yaml [key=value ...]."""
    cfg = cli_config(argv, description=main.__doc__, require_file=True)
    train(cfg)


if __name__ == "__main__":
    main()
