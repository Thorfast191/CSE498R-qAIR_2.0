"""Time real training steps of experiments (the Stage 1 T4 benchmark, CLAUDE.md section 7).

For each experiment config, this builds the real Trainer (same data, model, optimizer,
AMP and batch as `qair.train`), runs a few optimizer steps on epoch 0's batches and one
in-training evaluation, and projects the time of the whole run. It never writes a
checkpoint and does not touch any run folder; it appends one JSON line per experiment to
`results/bench.jsonl` (with the GPU name) so the numbers are kept with the run group.

If the effective batch does not fit in GPU memory, the micro-batch is halved until it
does (exact gradient accumulation, `train.micro_batch_size`), and the fitting value is
reported. Every model of one comparison must then run with a micro-batch that fits.

    python -m qair.bench configs/experiments/Q1_circuit.yaml configs/experiments/A5.yaml \
        configs/experiments/A8.yaml configs/experiments/B1_zhu_sym.yaml --steps 20
"""
from __future__ import annotations

import argparse
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from qair.config import load_config
from qair.paths import Paths, resolve_paths
from qair.train import Trainer, epoch_batches, make_trainer
from qair.utils.ckpt import env_info, git_info
from qair.utils.logging import append_jsonl
from qair.utils.params import count_real_params

SIX_HOURS = 6.0   # a Q1 run this long moves the softmax runs to free GPU time (section 7)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _is_oom(exc: BaseException, device: torch.device) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        device.type == "mps" and isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def time_steps(trainer: Trainer, steps: int, warmup: int) -> list[float]:
    """Seconds of `steps` real optimizer steps (after `warmup` untimed ones) on epoch 0's batches."""
    cfg = trainer.cfg
    trainer.data.train.set_epoch(cfg.seed, 0)
    batches = epoch_batches(cfg.seed, 0, len(trainer.data.train), cfg.train.batch_size)
    times = []
    for i in range(warmup + steps):
        sync(trainer.device)
        t0 = time.perf_counter()
        trainer.train_step(batches[i % len(batches)])      # raises on a non-finite loss
        sync(trainer.device)
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    return times


def bench_one(config: Path, overrides: list[str], steps: int, warmup: int, paths: Paths | None = None) -> dict[str, Any]:
    """Benchmark one experiment; return its record (also the line appended to bench.jsonl)."""
    cfg = load_config(config, overrides)
    trainer = make_trainer(cfg, paths, quiet=True)
    device = trainer.device
    micro = trainer.micro
    while True:
        try:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            elif device.type == "mps":
                torch.mps.empty_cache()
            trainer.micro = micro
            times = time_steps(trainer, steps, warmup)
            break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom(exc, device):
                raise
            trainer.optimizer.zero_grad(set_to_none=True)
            if device.type == "mps":
                torch.mps.empty_cache()
            if micro == 1:
                raise
            micro = max(1, micro // 2)
    sync(device)
    t0 = time.perf_counter()
    metrics = trainer.run_eval(trainer.eval_ds).metrics                    # no best.pt
    sync(device)
    eval_s = time.perf_counter() - t0
    step_s = sorted(times)[len(times) // 2]                       # median: robust to stragglers
    train_epoch_s = step_s * trainer.steps_per_epoch
    epoch_s = train_epoch_s + eval_s
    hours = epoch_s * cfg.train.max_epochs / 3600
    t = cfg.train
    if t.max_steps is not None:       # Stage B: a step budget, evaluated every eval_every steps
        n_evals = trainer.total_steps // t.eval_every if t.eval_every else trainer.budget_epochs()
        hours = (step_s * trainer.total_steps + eval_s * n_evals) / 3600
    return {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "exp_id": cfg.exp_id, "run_name": cfg.run_name, "model": cfg.model.name,
        "params_real": count_real_params(trainer.model),
        "batch_size": cfg.train.batch_size, "micro_batch_size": micro, "amp": trainer.amp,
        "steps_timed": len(times), "step_s_median": step_s, "step_s_mean": sum(times) / len(times),
        "steps_per_epoch": trainer.steps_per_epoch, "train_epoch_s": train_epoch_s, "eval_s": eval_s,
        "epoch_s": epoch_s, "max_epochs": cfg.train.max_epochs, "max_steps": cfg.train.max_steps,
        "total_steps": trainer.total_steps, "projected_hours": hours,
        "peak_mem_gb": (
            torch.cuda.max_memory_allocated(device) / 2 ** 30
            if device.type == "cuda"
            else (
                torch.mps.driver_allocated_memory() / 2 ** 30
                if device.type == "mps" and hasattr(torch.mps, "driver_allocated_memory")
                else None
            )
        ),
        "finite": math.isfinite(metrics["lm_loss"]),
        "env": env_info(), "git": git_info(),
    }


def summary(r: dict[str, Any]) -> str:
    mem = f", peak {r['peak_mem_gb']:.1f} GB" if r["peak_mem_gb"] is not None else ""
    if r.get("max_steps") is not None:
        return (f"{r['exp_id']:14s} {r['params_real']:>12,} params | step {r['step_s_median'] * 1000:.1f} ms, "
                f"eval {r['eval_s']:.1f} s -> at most {r['projected_hours'] * 60:.0f} min for "
                f"{r['total_steps']} steps (less with early stopping) | micro-batch "
                f"{r['micro_batch_size']}/{r['batch_size']}{mem}, amp={r['amp']}")
    return (f"{r['exp_id']:14s} {r['params_real']:>12,} params | step {r['step_s_median']:.3f}s x "
            f"{r['steps_per_epoch']} + eval {r['eval_s']:.1f}s = {r['epoch_s']:.1f}s/epoch -> "
            f"{r['projected_hours']:.2f} h for {r['max_epochs']} epochs | micro-batch "
            f"{r['micro_batch_size']}/{r['batch_size']}{mem}, amp={r['amp']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+", type=Path, help="experiment YAMLs")
    parser.add_argument("--steps", type=int, default=20, help="timed optimizer steps per experiment")
    parser.add_argument("--warmup", type=int, default=3, help="untimed steps first (CUDA warm-up)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides for every config")
    args = parser.parse_args(argv)
    paths = resolve_paths(load_config(args.configs[0], args.set).paths)
    env = env_info()
    print(f"benchmark on {env['gpu'] or 'cpu'} (torch {env['torch']}, CUDA {env['cuda']}, MPS {env.get('mps')})",
          flush=True)
    for config in args.configs:
        record = bench_one(config, args.set, args.steps, args.warmup, paths)
        append_jsonl(paths.results / "bench.jsonl", record)
        print(summary(record), flush=True)
        if record["model"] == "quantum_gpt" and record["projected_hours"] >= SIX_HOURS:
            print(f"  -> {record['exp_id']} projects to >= {SIX_HOURS:g} h per run: per section 7, move the "
                  "softmax runs (B1 seeds, A5, B3) to free GPU time", flush=True)
    print(f"appended to {paths.results / 'bench.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
