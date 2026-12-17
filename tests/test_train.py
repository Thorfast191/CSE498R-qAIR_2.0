"""Tests for the training loop: exact resume, exact gradient accumulation, schedule,
weight-decay groups, early stopping and the final run records (CPU, fake data)."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch

from qair.config import Config, validate
from qair.models.registry import build_model
from qair.models.softmax_gpt import SoftmaxAttention
from qair.paths import resolve_paths
from qair.train import Trainer, epoch_batches, is_better, lr_at, param_groups, train
from qair.utils.ckpt import load_checkpoint
from qair.utils.logging import read_csv
from qair.utils.params import count_real_params

COMPARED = ("step", "epoch", "loss", "lr", "grad_norm")  # timing columns naturally differ


def tiny_cfg(fake_cfg: Config, root: Path, model: dict | None = None, **train_kw) -> Config:
    """A 2-layer, d_model=16 softmax GPT (or, through `model`, any model settings) on the 4
    fake training problems: batch 2, so 2 steps per epoch, 4 epochs = 8 steps, evaluating
    on valid after every epoch."""
    cfg = copy.deepcopy(fake_cfg)
    cfg.exp_id = "tiny"
    cfg.paths.root = str(root)
    cfg.model.n_qubits, cfg.model.n_heads, cfg.model.n_layers = 3, 2, 2
    for key, value in (model or {}).items():
        setattr(cfg.model, key, value)
    t = cfg.train
    t.batch_size, t.max_epochs, t.warmup_steps, t.lr, t.log_every, t.patience = 2, 4, 2, 1e-2, 1, "off"
    for key, value in train_kw.items():
        setattr(t, key, value)
    validate(cfg)
    return cfg


def results(cfg: Config) -> Path:
    return resolve_paths(cfg.paths).results / cfg.run_name


def checkpoint(cfg: Config, name: str) -> dict:
    return load_checkpoint(resolve_paths(cfg.paths).run_dir(cfg.run_name) / name)


@pytest.mark.parametrize("stop_at", [2, 3])  # 2: at an epoch boundary, before its eval; 3: mid-epoch
def test_resumed_training_is_bit_identical_to_uninterrupted(fake_cfg, tmp_path, stop_at) -> None:
    straight = tiny_cfg(fake_cfg, tmp_path / "a")
    final_a = train(straight, quiet=True)

    interrupted = tiny_cfg(fake_cfg, tmp_path / "b", stop_after_steps=stop_at)
    assert interrupted.run_name == straight.run_name          # session settings are not hashed
    paused = train(interrupted, quiet=True)
    assert paused == {"status": "paused", "run_name": straight.run_name, "step": stop_at}
    assert checkpoint(interrupted, "last.pt")["step"] == stop_at
    final_b = train(tiny_cfg(fake_cfg, tmp_path / "b"), quiet=True)   # same command, resumes

    rows = lambda cfg, name: [{k: r[k] for k in COMPARED if k in r}  # noqa: E731
                              for r in read_csv(results(cfg) / name)]
    assert len(rows(straight, "train_log.csv")) == 8
    assert rows(straight, "train_log.csv") == rows(interrupted, "train_log.csv")
    eval_cols = lambda cfg: [(r["step"], r["acc"], r["lm_loss"], r["nll2"])  # noqa: E731
                             for r in read_csv(results(cfg) / "eval_log.csv")]
    assert len(eval_cols(straight)) == 4 and eval_cols(straight) == eval_cols(interrupted)
    for name in ("last.pt", "best.pt"):
        a, b = checkpoint(straight, name)["model"], checkpoint(interrupted, name)["model"]
        assert all(torch.equal(a[k], b[k]) for k in a), name
    opt_a, opt_b = checkpoint(straight, "last.pt")["optimizer"], checkpoint(interrupted, "last.pt")["optimizer"]
    assert all(torch.equal(opt_a["state"][i]["exp_avg_sq"], opt_b["state"][i]["exp_avg_sq"]) for i in opt_a["state"])
    assert final_a["metrics"] == final_b["metrics"] and final_a["best"] == final_b["best"]


def test_gradient_accumulation_is_exact(fake_cfg, tmp_path) -> None:
    """One update on a batch of 4 (different lengths, so different padding) gives the same
    loss and weights whether it runs as 1 micro-batch of 4 or 4 micro-batches of 1."""
    whole = Trainer(tiny_cfg(fake_cfg, tmp_path / "a", batch_size=4), quiet=True)
    parts = Trainer(tiny_cfg(fake_cfg, tmp_path / "b", batch_size=4, micro_batch_size=1), quiet=True)
    assert len({len(whole.data.train[i]["input_ids"]) for i in range(4)}) > 1
    a, b = whole.train_step([0, 1, 2, 3]), parts.train_step([0, 1, 2, 3])
    assert a["loss"] == pytest.approx(b["loss"], rel=1e-6)
    assert a["grad_norm"] == pytest.approx(b["grad_norm"], rel=1e-5)
    for (name, p), q in zip(whole.model.named_parameters(), parts.model.parameters()):
        assert torch.allclose(p, q, atol=1e-6), name


def test_data_order_is_a_function_of_seed_and_epoch() -> None:
    assert epoch_batches(0, 3, 10, 4) == epoch_batches(0, 3, 10, 4)
    assert epoch_batches(0, 3, 10, 4) != epoch_batches(0, 4, 10, 4)
    assert epoch_batches(0, 3, 10, 4) != epoch_batches(1, 3, 10, 4)
    batches = epoch_batches(0, 0, 10, 4)
    assert [len(b) for b in batches] == [4, 4, 2] and sorted(sum(batches, [])) == list(range(10))


def test_learning_rate_schedule() -> None:
    lr = lambda s: lr_at(s, base_lr=1.0, warmup=10, total=110, min_ratio=0.1)  # noqa: E731
    assert lr(0) == pytest.approx(0.1) and lr(9) == pytest.approx(1.0)
    assert lr(10) == pytest.approx(1.0) and lr(60) == pytest.approx(0.55)
    assert lr(110) == pytest.approx(0.1) and lr(500) == pytest.approx(0.1)
    after = [lr(s) for s in range(10, 111)]
    assert all(x >= y for x, y in zip(after, after[1:]))


def test_constant_learning_rate_schedule() -> None:
    flat = [lr_at(s, 1e-4, warmup=0, total=100, min_ratio=0.1, schedule="constant") for s in (0, 1, 99, 500)]
    assert flat == [1e-4] * 4
    warm = lambda s: lr_at(s, 1.0, warmup=4, total=100, min_ratio=0.1, schedule="constant")  # noqa: E731
    assert [warm(s) for s in range(6)] == pytest.approx([0.25, 0.5, 0.75, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        lr_at(10, 1.0, warmup=0, total=100, min_ratio=0.1, schedule="linear")


def test_constant_schedule_is_used_in_training(fake_cfg, tmp_path) -> None:
    cfg = tiny_cfg(fake_cfg, tmp_path, lr_schedule="constant", warmup_steps=0, lr=3e-3)
    train(cfg, quiet=True)
    assert {float(r["lr"]) for r in read_csv(results(cfg) / "train_log.csv")} == {3e-3}


def test_hop_filters_train_select_and_report_blocks(fake_cfg, tmp_path) -> None:
    """Fake data hops: train 3/2/4/2, valid 2/3, test 2/3. Training on 2 hops: model
    selection sees only the 2-hop valid problem, and the 3-hop ones are a held-out block."""
    cfg = copy.deepcopy(tiny_cfg(fake_cfg, tmp_path))
    cfg.data.train_hops = 2
    validate(cfg)
    trainer = Trainer(cfg, quiet=True)
    data = trainer.data
    assert {r["meta"]["n_steps"] for r in data.train.records} == {2} and len(data.train) == 2
    assert [len(data.valid), len(data.valid_ood), len(data.test), len(data.test_ood)] == [1, 1, 1, 1]
    assert trainer.eval_ds is data.valid                      # selection: in-distribution only
    assert [name for name, _ in data.blocks("test")] == ["test", "test_ood"]

    record = trainer.run()
    m = record["metrics"]
    assert set(m) == {"valid", "valid_ood", "test", "test_ood"}
    assert (m["test"]["hops"], m["test"]["held_out"]) == ("2", False)
    assert (m["test_ood"]["hops"], m["test_ood"]["held_out"]) == ("3", True)
    assert m["test_ood"]["n"] == 1 and set(m["test_ood"]["shots"]) == {"1", "10", "100", "1000"}
    assert record["settings"]["train_hops"] == 2 and record["settings"]["train_size"] == 2
    for name in ("predictions_valid_ood.csv", "predictions_test_ood.csv"):
        assert (results(cfg) / name).exists(), name


def test_without_hop_filters_nothing_is_held_out(fake_cfg, tmp_path) -> None:
    data = Trainer(tiny_cfg(fake_cfg, tmp_path), quiet=True).data
    assert data.valid_ood is None and data.test_ood is None and len(data.train) == 4
    assert [name for name, _ in data.blocks("valid")] == ["valid"]


@pytest.mark.parametrize("hops, message", [(9, "no training examples"), (4, "no valid examples")])
def test_hop_filters_that_empty_a_split_raise(fake_cfg, tmp_path, hops, message) -> None:
    cfg = copy.deepcopy(tiny_cfg(fake_cfg, tmp_path))
    cfg.data.train_hops = hops            # 4: trains on one problem, but valid has no 4-hop one
    with pytest.raises(ValueError, match=message):
        Trainer(cfg, quiet=True)


def test_weight_decay_only_on_matrices_and_embeddings() -> None:
    from qair.config import ModelConfig
    model = build_model(ModelConfig(n_qubits=3, n_heads=2, n_layers=2, max_len=16), 20)
    decay, other = param_groups(model, 0.1)
    decay_ids = {id(p) for p in decay["params"]}
    assert id(model.tok.weight) in decay_ids and id(model.pos.weight) in decay_ids
    assert id(model.blocks[0].mlp.fc.weight) in decay_ids
    attn = model.blocks[0].attn
    assert isinstance(attn, SoftmaxAttention)
    no_decay = {id(p) for p in other["params"]}
    for p in (attn.log_temperature, attn.qkv.bias, model.ln_f.weight, model.blocks[0].ln1.bias):
        assert id(p) in no_decay
    assert other["weight_decay"] == 0.0
    assert len(decay_ids) + len(no_decay) == len(list(model.parameters()))


def test_weight_decay_all_exempts_quantum_angles_and_sharpness() -> None:
    from qair.config import ModelConfig
    from qair.layers.circuit import CircuitGate
    from qair.layers.quantum_block import InterferenceAttention

    model = build_model(ModelConfig(name="quantum_gpt", n_qubits=3, n_heads=2, n_layers=2, max_len=16), 20)
    decay, other = param_groups(model, 0.01, which="all")
    decay_ids, no_decay = {id(p) for p in decay["params"]}, {id(p) for p in other["params"]}
    assert decay["weight_decay"] == 0.01 and other["weight_decay"] == 0.0
    assert len(decay_ids) + len(no_decay) == len(list(model.parameters()))
    for module in model.modules():
        if isinstance(module, CircuitGate):
            assert id(module.angles) in no_decay
        elif isinstance(module, InterferenceAttention):
            assert id(module.log_sharpness) in no_decay
            assert id(module.encode.re.weight) in decay_ids
            assert id(module.encode.im.weight) in decay_ids
            assert id(module.measure.weight) in decay_ids
    assert id(model.blocks[0].mlp.fc.weight) in decay_ids and id(model.tok.weight) in decay_ids

    s_model = build_model(ModelConfig(name="softmax_gpt", n_qubits=3, n_heads=2, n_layers=2, max_len=16), 20)
    decay_s, other_s = param_groups(s_model, 0.01, which="all")
    assert other_s["params"] == []
    assert id(s_model.blocks[0].attn.log_temperature) in {id(p) for p in decay_s["params"]}


def test_ties_in_accuracy_are_broken_by_loss() -> None:
    assert is_better(0.6, 9.0, 0.5, 1.0)
    assert is_better(0.5, 0.9, 0.5, 1.0) and not is_better(0.5, 1.1, 0.5, 1.0)
    assert not is_better(0.4, 0.1, 0.5, 1.0)


def test_early_stopping_with_patience(fake_cfg, tmp_path) -> None:
    """lr = 0: nothing improves after the first evaluation, so patience 1 stops after 2."""
    cfg = tiny_cfg(fake_cfg, tmp_path, lr=0.0, patience=1, max_epochs=10)
    record = train(cfg, quiet=True)
    assert record["status"] == "early_stopped" and record["epochs"] == 2 and record["best"]["epoch"] == 1


def test_finished_run_records_and_is_not_retrained(fake_cfg, tmp_path) -> None:
    cfg = tiny_cfg(fake_cfg, tmp_path)
    record = train(cfg, quiet=True)
    assert record["status"] == "completed" and record["steps"] == 8
    assert set(record["metrics"]) == {"valid", "test"}
    assert record["params_real"] == count_real_params(Trainer(cfg, quiet=True).model)
    assert set(record["metrics"]["test"]["shots"]) == {"1", "10", "100", "1000"}
    ledger = resolve_paths(cfg.paths).results / "runs.jsonl"
    assert len(ledger.read_text().splitlines()) == 1
    assert json.loads(ledger.read_text())["run_name"] == cfg.run_name
    for name in ("train_log.csv", "eval_log.csv", "epoch_log.csv", "predictions_valid.csv",
                 "predictions_test.csv", "final.json"):
        assert (results(cfg) / name).exists(), name
    epochs = read_csv(results(cfg) / "epoch_log.csv")
    assert len(epochs) == 4 and all(math.isfinite(float(r["est_full_min"])) for r in epochs)

    again = train(cfg, quiet=True)                       # same command: nothing is retrained
    assert again["finished_at"] == record["finished_at"]
    assert len(ledger.read_text().splitlines()) == 1


def test_target_accuracy_stops_the_smoke_style_run(fake_cfg, tmp_path) -> None:
    cfg = tiny_cfg(fake_cfg, tmp_path, eval_split="train", target_acc=0.0)
    record = train(cfg, quiet=True)
    assert record["status"] == "target_reached" and record["epochs"] == 1
    assert set(record["metrics"]) == {"train", "test"}


@pytest.mark.parametrize("model", [
    dict(name="quantum_gpt", dropout=0.1),                          # Q1-circuit, coefficient dropout on
    dict(name="quantum_gpt", mixing="incoherent", dropout=0.1),    # A8
    dict(name="softmax_gpt", early_collapse=True, match_params_to="quantum_gpt"),   # A7c
], ids=["Q1-circuit", "A8", "A7c"])
def test_phase3_models_resume_bit_identically(fake_cfg, tmp_path, model) -> None:
    """Exact resume for the Phase 3 models, mid-epoch, including the RNG of the coefficient
    dropout and the per-epoch attention diagnostics (which must not consume randomness)."""
    straight = tiny_cfg(fake_cfg, tmp_path / "a", model)
    final_a = train(straight, quiet=True)
    train(tiny_cfg(fake_cfg, tmp_path / "b", model, stop_after_steps=3), quiet=True)
    final_b = train(tiny_cfg(fake_cfg, tmp_path / "b", model), quiet=True)
    interrupted = tiny_cfg(fake_cfg, tmp_path / "b", model)
    for name in ("train_log.csv", "attention_log.csv") if model["name"] == "quantum_gpt" else ("train_log.csv",):
        cols = lambda cfg: [{k: v for k, v in r.items() if not k.endswith("_s")}  # noqa: E731
                            for r in read_csv(results(cfg) / name)]
        assert cols(straight) == cols(interrupted) and len(cols(straight)) >= 4, name
    a, b = checkpoint(straight, "last.pt")["model"], checkpoint(interrupted, "last.pt")["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert final_a["metrics"] == final_b["metrics"]


def test_quantum_run_records_its_settings_and_diagnostics(fake_cfg, tmp_path) -> None:
    cfg = tiny_cfg(fake_cfg, tmp_path, dict(name="quantum_gpt"))
    record = train(cfg, quiet=True)
    settings = record["settings"]
    assert settings["gate_type"] == "circuit" and settings["mixing"] == "coherent"
    assert settings["born_head"] is False and "tie_embeddings" in settings   # the baselines' head (D2)
    assert "match_params_to" not in settings
    diag = read_csv(results(cfg) / "attention_log.csv")
    assert len(diag) == 4 and {"l0_beta_min", "l1_entropy", "l1_norm2"} <= set(diag[0])
    softmax = train(tiny_cfg(fake_cfg, tmp_path / "s"), quiet=True)
    assert "gate_type" not in softmax["settings"] and softmax["settings"]["mlp_hidden"] == 64
    assert not (results(tiny_cfg(fake_cfg, tmp_path / "s")) / "attention_log.csv").exists()


def test_benchmark_times_real_steps_and_writes_no_checkpoint(fake_cfg, tmp_path) -> None:
    from qair.bench import bench_one, summary
    from qair.config import save_config
    cfg = tiny_cfg(fake_cfg, tmp_path, dict(name="quantum_gpt"))
    path = tmp_path / "q.yaml"
    save_config(cfg, path)
    record = bench_one(path, [], steps=2, warmup=1)
    assert record["finite"] and record["steps_timed"] == 2 and record["micro_batch_size"] == 2
    assert record["projected_hours"] > 0 and record["run_name"] == cfg.run_name
    assert not resolve_paths(cfg.paths).run_dir(cfg.run_name).exists()      # nothing written
    assert "h for 4 epochs" in summary(record)
