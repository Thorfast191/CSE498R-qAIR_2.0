"""Tests for the config system: YAML inheritance, typed overrides, strictness, hashing."""
from __future__ import annotations

from pathlib import Path

import pytest

from qair.config import (
    Config,
    QUANTUM_ONLY_SETTINGS,
    ConfigError,
    cli_config,
    config_hash,
    load_config,
    parse_hops,
    save_config,
    unused_model_settings,
)
from qair.paths import REPO_ROOT


def write(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_dataclass_defaults_match_base_yaml() -> None:
    """configs/base.yaml and the dataclass defaults must never drift apart."""
    assert load_config(REPO_ROOT / "configs" / "base.yaml") == Config()


def test_base_inheritance_child_wins(tmp_path: Path) -> None:
    write(tmp_path, "base.yaml", "exp_id: base\ntrain: {lr: 0.1, batch_size: 8}\n")
    child = write(tmp_path, "exp/child.yaml", "_base_: [../base.yaml]\nexp_id: child\ntrain: {lr: 0.2}\n")
    cfg = load_config(child)
    assert (cfg.exp_id, cfg.train.lr, cfg.train.batch_size) == ("child", 0.2, 8)


def test_later_bases_override_earlier_ones(tmp_path: Path) -> None:
    write(tmp_path, "a.yaml", "model: {n_qubits: 4, n_layers: 2}\n")
    write(tmp_path, "b.yaml", "model: {n_qubits: 5}\n")
    child = write(tmp_path, "c.yaml", "_base_: [a.yaml, b.yaml]\n")
    cfg = load_config(child)
    assert (cfg.model.n_qubits, cfg.model.n_layers) == (5, 2)


def test_base_cycle_raises(tmp_path: Path) -> None:
    write(tmp_path, "a.yaml", "_base_: [b.yaml]\n")
    write(tmp_path, "b.yaml", "_base_: [a.yaml]\n")
    with pytest.raises(ConfigError, match="cycle"):
        load_config(tmp_path / "a.yaml")


def test_unknown_yaml_key_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="d_modle"):
        load_config(write(tmp_path, "bad.yaml", "model: {d_modle: 3}\n"))


def test_overrides_are_parsed_and_typed() -> None:
    cfg = load_config(None, [
        "train.lr=1e-3", "model.n_layers=2", "train.wandb=true",
        "exp_id=Q1", "seed=3", "paths.root=/tmp/qair",
    ])
    assert isinstance(cfg.train.lr, float) and cfg.train.lr == pytest.approx(1e-3)
    assert (cfg.model.n_layers, cfg.train.wandb, cfg.exp_id, cfg.seed) == (2, True, "Q1", 3)
    assert cfg.paths.root == "/tmp/qair"


def test_float_without_dot_is_accepted() -> None:
    """YAML 1.1 reads `3e-4` as a string; float fields must still accept it."""
    assert load_config(None, ["train.lr=3e-4"]).train.lr == pytest.approx(3e-4)


def test_int_is_accepted_for_float_field() -> None:
    cfg = load_config(None, ["train.grad_clip=2"])
    assert isinstance(cfg.train.grad_clip, float) and cfg.train.grad_clip == 2.0


def test_null_override_for_optional_field() -> None:
    assert load_config(None, ["paths.root=null"]).paths.root is None


@pytest.mark.parametrize("bad", [
    "train.lrr=1",          # misspelt key
    "nosuch=1",             # unknown top-level key
    "nosuch.x=1",           # unknown section
    "train=1",              # section replaced by a scalar
    "model.n_layers=abc",   # wrong type
    "model.n_layers=2.5",   # float for int
    "train.wandb=1",        # int for bool
    "exp_id=5",             # int for str (must be quoted)
    "seed",                 # no '='
])
def test_bad_overrides_raise(bad: str) -> None:
    with pytest.raises(ConfigError):
        load_config(None, [bad])


def test_hash_ignores_seed_and_paths_but_not_hyperparameters() -> None:
    a = load_config(None, ["seed=1", "paths.root=/a"])
    b = load_config(None, ["seed=2", "paths.root=/b"])
    c = load_config(None, ["train.lr=1e-3"])
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(c)
    assert len(config_hash(a)) == 10


def test_save_then_load_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(None, ["train.lr=1e-3", "exp_id=X", "seed=4", "paths.root=/r"])
    save_config(cfg, tmp_path / "run" / "config.yaml")
    assert load_config(tmp_path / "run" / "config.yaml") == cfg
    assert not list((tmp_path / "run").glob("*.tmp"))


def test_run_name_contains_settings_hash_and_seed() -> None:
    # A model that uses every setting (Phase 3's quantum model; the config layer accepts
    # the name before the registry knows it).
    cfg = load_config(None, ["exp_id=Q1", "seed=2", "model.name=quantum_gpt", "model.n_qubits=5",
                             "model.circuit_layers=3", "model.think_steps=2",
                             "data.train_subset=1000", "train.max_epochs=20", "train.patience=off"])
    assert cfg.run_name == f"Q1_q5c3k2_n1000_e20poff_{config_hash(cfg)[:6]}_s2"


def test_softmax_run_name_leaves_out_circuit_layers_and_think_steps() -> None:
    cfg = load_config(None, ["exp_id=B1", "model.n_qubits=5"])
    assert cfg.run_name == f"B1_q5_nfull_e50p10_{config_hash(cfg)[:6]}_s0"   # n_qubits always stays
    assert unused_model_settings(cfg.model) == ("circuit_layers", "think_steps", *QUANTUM_ONLY_SETTINGS)
    # The quantum model uses every setting except parameter matching (only baselines are
    # matched to it). Its head is the baselines' (decision D2), so it can be tied like theirs;
    # the optional Born head cannot share the real embedding.
    assert unused_model_settings(load_config(None, ["model.name=quantum_gpt"]).model) == ("match_params_to",)
    assert unused_model_settings(load_config(None, ["model.name=quantum_gpt", "model.born_head=true"]).model) == \
        ("tie_embeddings", "match_params_to")
    with pytest.raises(ConfigError, match="encoding"):
        load_config(None, ["model.name=quantum_gpt", "model.encoding=sphere"])


def test_width_follows_n_qubits() -> None:
    m = load_config(None, ["model.n_qubits=4", "model.n_heads=4"]).model
    assert (m.d_head, m.d_model) == (16, 64)
    assert (Config().model.d_head, Config().model.d_model) == (64, 256)


def test_union_settings_accept_keyword_or_integer() -> None:
    assert load_config(None, ["data.train_subset=full"]).data.train_subset == "full"
    assert load_config(None, ["data.train_subset=500"]).data.train_subset == 500
    assert load_config(None, ["train.patience=7"]).train.patience == 7
    # YAML 1.1 reads a bare `off` as false; it must still mean "no early stopping".
    assert load_config(None, ["train.patience=off"]).train.patience == "off"
    assert load_config(None, ["train.patience='off'"]).train.patience == "off"


@pytest.mark.parametrize("bad", [
    "model.n_qubits=2", "model.n_qubits=8", "model.circuit_layers=0", "model.circuit_layers=9",
    "model.think_steps=3", "model.think_steps=2",          # K > 0 is not allowed for softmax_gpt
    "data.train_subset=0", "data.train_subset=half", "data.fmt=cot2",
    "train.max_epochs=0", "train.patience=0", "train.patience=true", "train.patience=never",
    "seed=-1", "train.eval_split=test", "train.micro_batch_size=128", "eval.split=dev",
    "exp_id='a b'",
    "train.lr_schedule=linear", "train.weight_decay=-0.1", "train.lr=-1", "train.warmup_steps=-1",
    "train.min_lr_ratio=2", "model.n_heads=0", "model.n_layers=0",
    "data.train_hops=0", "data.train_hops=4-3", "data.train_hops=three", "data.eval_hops=3-",
    "data.train_hops=true",
])
def test_invalid_settings_raise(bad: str) -> None:
    with pytest.raises(ConfigError):
        load_config(None, [bad])


def test_hash_ignores_session_and_eval_settings_but_not_training_ones() -> None:
    base = config_hash(load_config(None, []))
    for same in ("train.max_minutes=30", "train.stop_after_steps=5", "train.log_every=1",
                 "train.micro_batch_size=16", "train.ckpt_every=100", "train.wandb=true",
                 "eval.shot_repeats=3", "eval.batch_size=8", "seed=9"):
        assert config_hash(load_config(None, [same])) == base, same
    for different in ("train.max_epochs=10", "train.patience=off", "data.train_subset=100",
                      "model.n_qubits=5", "data.fmt=cot"):
        assert config_hash(load_config(None, [different])) != base, different


def test_hash_and_run_name_ignore_settings_the_model_does_not_use() -> None:
    softmax = load_config(None, [])
    assert softmax.model.name == "softmax_gpt"
    ignored = load_config(None, ["model.circuit_layers=2"])          # softmax has no circuit
    assert (config_hash(ignored), ignored.run_name) == (config_hash(softmax), softmax.run_name)
    # A model that uses them (or any model not listed as ignoring them) keeps them.
    quantum = load_config(None, ["model.name=quantum_gpt"])
    for different in ("model.circuit_layers=2", "model.think_steps=2"):
        other = load_config(None, ["model.name=quantum_gpt", different])
        assert config_hash(other) != config_hash(quantum), different
        assert other.run_name != quantum.run_name, different


def test_cli_can_require_a_config_file() -> None:
    with pytest.raises(SystemExit):
        cli_config(["seed=1"], require_file=True)


def test_cli_splits_file_and_overrides(tmp_path: Path) -> None:
    path = write(tmp_path, "c.yaml", "exp_id: from_file\n")
    cfg = cli_config([str(path), "seed=7"])
    assert (cfg.exp_id, cfg.seed) == ("from_file", 7)
    with pytest.raises(SystemExit):
        cli_config([str(path), str(path)])


# --------------------------------------------------------------------------------------
# Settings added for the Zhu et al. recipe (CLAUDE.md §7, "Training recipe")
# --------------------------------------------------------------------------------------
def test_parse_hops() -> None:
    assert parse_hops("all") is None
    assert parse_hops(4) == parse_hops("4") == {4}
    assert parse_hops("3-4") == {3, 4} and parse_hops("3-6") == {3, 4, 5, 6}
    for bad in (0, "0-2", "4-3", "x", "3-", True):
        with pytest.raises(ValueError):
            parse_hops(bad)


def test_hop_settings_accept_all_number_or_range() -> None:
    assert load_config(None, ["data.train_hops=3-4"]).data.train_hops == "3-4"
    assert load_config(None, ["data.train_hops=4"]).data.train_hops == 4
    assert load_config(None, ["data.eval_hops=all"]).data.eval_hops == "all"


def test_disjoint_train_and_eval_hops_raise() -> None:
    """No in-distribution validation set would be left for model selection."""
    with pytest.raises(ConfigError, match="no hops"):
        load_config(None, ["data.train_hops=3-4", "data.eval_hops=5-6"])
    load_config(None, ["data.train_hops=3-4", "data.eval_hops=4-6"])  # overlap is fine


def test_runs_that_already_exist_keep_their_names() -> None:
    """New settings at their default must not change the hash: these two runs are on
    Drive (Full_Run_B1_01 / Full_Run_B2_01) and `qair.report` must still find them."""
    overrides = ["seed=0", "data.train_subset=full", "train.max_epochs=50", "train.patience=off",
                 "model.n_qubits=6", "model.circuit_layers=4", "model.think_steps=0"]
    experiments = REPO_ROOT / "configs" / "experiments"
    assert load_config(experiments / "B1.yaml", overrides).run_name == "B1_q6_nfull_e50poff_41f185_s0"
    assert load_config(experiments / "B2.yaml", overrides).run_name == "B2_q6_nfull_e50poff_8c8c18_s0"


def test_new_settings_change_the_hash_once_they_leave_their_default() -> None:
    base = config_hash(load_config(None, []))
    for same in ("data.train_hops=all", "data.eval_hops=all", "train.lr_schedule=cosine"):
        assert config_hash(load_config(None, [same])) == base, same
    for different in ("data.train_hops=3-4", "data.eval_hops=3-5", "train.lr_schedule=constant",
                      "train.weight_decay=0.01", "model.n_heads=12", "model.n_layers=2"):
        assert config_hash(load_config(None, [different])) != base, different


@pytest.mark.parametrize("experiment", ["B1_zhu", "B2_zhu"])
def test_zhu_experiments_use_the_shared_recipe(experiment: str) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "experiments" / f"{experiment}.yaml")
    m, t, d = cfg.model, cfg.train, cfg.data
    assert (m.n_layers, m.n_heads, m.n_qubits, m.d_model) == (2, 12, 6, 768)
    assert (t.lr, t.lr_schedule, t.warmup_steps, t.weight_decay, t.betas) == (1e-4, "constant", 0, 0.01, [0.9, 0.95])
    assert (t.batch_size, t.max_epochs, t.patience, t.ckpt_every) == (64, 300, "off", None)
    assert (d.train_hops, d.eval_hops, d.train_subset) == ("3-4", "all", "full")
    assert d.fmt == {"B1_zhu": "no_cot", "B2_zhu": "cot"}[experiment]
    assert cfg.run_name.startswith(f"{experiment}_q6_nfull_e300poff_")


def test_every_experiment_config_loads() -> None:
    for path in sorted((REPO_ROOT / "configs" / "experiments").glob("*.yaml")):
        assert load_config(path).exp_id == path.stem, path.name


def test_brief_summary_explains_the_model(capsys) -> None:
    from qair.config import main

    path = REPO_ROOT / "configs" / "experiments" / "B1_zhu.yaml"
    main(["--brief", str(path), "seed=1"])
    out = capsys.readouterr().out
    assert "no qubits" in out and "width 768 = 12 heads x 64, 2 layers" in out
    assert "lr 0.0001 constant (warmup 0)" in out and "train hops 3-4" in out
    assert f"run name: {load_config(path, ['seed=1']).run_name}" in out
    quantum = load_config(None, ["model.name=quantum_gpt", "model.n_qubits=5"])
    from qair.config import describe
    assert "5 qubits per head (32 amplitudes)" in describe(quantum) and "classically simulated" in describe(quantum)
