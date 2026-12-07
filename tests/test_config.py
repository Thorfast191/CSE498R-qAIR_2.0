"""Tests for the config system: YAML inheritance, typed overrides, strictness, hashing."""
from __future__ import annotations

from pathlib import Path

import pytest

from qair.config import (
    Config,
    ConfigError,
    cli_config,
    config_hash,
    load_config,
    save_config,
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
    write(tmp_path, "a.yaml", "model: {d_model: 64, n_layers: 2}\n")
    write(tmp_path, "b.yaml", "model: {d_model: 128}\n")
    child = write(tmp_path, "c.yaml", "_base_: [a.yaml, b.yaml]\n")
    cfg = load_config(child)
    assert (cfg.model.d_model, cfg.model.n_layers) == (128, 2)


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


def test_run_name() -> None:
    assert load_config(None, ["exp_id=Q1", "seed=2"]).run_name == "Q1_s2"


def test_cli_splits_file_and_overrides(tmp_path: Path) -> None:
    path = write(tmp_path, "c.yaml", "exp_id: from_file\n")
    cfg = cli_config([str(path), "seed=7"])
    assert (cfg.exp_id, cfg.seed) == ("from_file", 7)
    with pytest.raises(SystemExit):
        cli_config([str(path), str(path)])
