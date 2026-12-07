"""Experiment configuration: dataclasses, YAML loading and command-line overrides.

A config is resolved in three layers, each overriding the one before:

1. the dataclass defaults below (kept equal to `configs/base.yaml`, which a test checks);
2. a YAML file, which may inherit from other YAML files through a `_base_` list
   (paths relative to that file; later bases override earlier ones, the file itself wins);
3. `key.sub=value` overrides from the command line, e.g. `train.lr=1e-3 seed=2`.
   Values are parsed as YAML, so `1e-3`, `true`, `null` and `[1, 2]` work.

Unknown keys and wrongly typed values raise `ConfigError`, so a typo can never be ignored
silently. Usage: `python -m qair.config [CONFIG.yaml] [key.sub=value ...]` prints the
resolved config, its hash, the run name and the resolved paths.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import os
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, TypeVar

import yaml

from qair.utils.hashing import sha1_json

BASE_KEY = "_base_"
T = TypeVar("T")


class ConfigError(ValueError):
    """Raised for unknown keys, wrong types, bad overrides or `_base_` cycles."""


# --------------------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------------------
@dataclass
class PathsConfig:
    """Where data and artefacts live. `None` falls back to env vars, then a local default
    (see `qair.paths.resolve_paths`)."""

    root: str | None = None
    scratch: str | None = None


@dataclass
class DataConfig:
    """Dataset source and preprocessing settings.

    The source values (repo, pinned commit, SHA-256 per split) live in
    `configs/data/<name>.yaml`; the defaults here are deliberately empty so the provenance
    has a single home.
    """

    name: str = "prosqa"
    source_repo: str | None = None
    source_commit: str | None = None
    url_template: str | None = None  # placeholders: {repo} {commit} {split}
    sha256: dict[str, str] = field(default_factory=dict)  # split -> expected SHA-256
    expected_counts: dict[str, int] = field(default_factory=dict)  # split -> asserted size
    fmt: str = "no_cot"  # target format, applied in dataset.py: "no_cot" or "cot"


@dataclass
class ModelConfig:
    """Architecture settings shared by all models (extended in Phases 2-3)."""

    name: str = "softmax_gpt"
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    max_len: int = 512


@dataclass
class TrainConfig:
    """Optimisation settings (CLAUDE.md section 7 defaults; extended in Phase 2)."""

    lr: float = 3e-4
    warmup_steps: int = 500
    weight_decay: float = 0.1
    batch_size: int = 64
    grad_clip: float = 1.0
    wandb: bool = False


@dataclass
class Config:
    """A fully resolved experiment configuration."""

    exp_id: str = "debug"
    seed: int = 0
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def run_name(self) -> str:
        """Checkpoint/run folder name: `{exp_id}_s{seed}`."""
        return f"{self.exp_id}_s{self.seed}"


# --------------------------------------------------------------------------------------
# YAML files and overrides (plain dicts)
# --------------------------------------------------------------------------------------
def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict: `override` merged into `base`, recursing into nested dicts."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def read_yaml(path: str | Path) -> dict:
    """Read a YAML config file and resolve its `_base_` chain into one dict."""
    return _read_yaml(Path(path).resolve(), stack=())


def _read_yaml(path: Path, stack: tuple[Path, ...]) -> dict:
    if path in stack:
        chain = " -> ".join(str(p) for p in (*stack, path))
        raise ConfigError(f"`{BASE_KEY}` cycle: {chain}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    bases = data.pop(BASE_KEY, [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for base in bases:
        merged = deep_merge(merged, _read_yaml((path.parent / base).resolve(), (*stack, path)))
    return deep_merge(merged, data)


def parse_override(text: str) -> tuple[list[str], Any]:
    """Split `"a.b=value"` into `(["a", "b"], value)`, parsing `value` as YAML."""
    key, sep, raw = text.partition("=")
    key = key.strip()
    if not sep or not key:
        raise ConfigError(f"override must look like key.sub=value, got {text!r}")
    return key.split("."), yaml.safe_load(raw)


def apply_overrides(data: dict, overrides: Iterable[str]) -> dict:
    """Return a copy of `data` with each `key.sub=value` override applied.

    Every key must already exist (the defaults contain every valid key), so a misspelt
    override fails here with a clear message instead of being ignored.
    """
    data = copy.deepcopy(data)
    for text in overrides:
        keys, value = parse_override(text)
        node = data
        for i, key in enumerate(keys[:-1]):
            if not isinstance(node.get(key), dict):
                raise ConfigError(f"unknown config section {'.'.join(keys[: i + 1])!r} in {text!r}")
            node = node[key]
        if keys[-1] not in node:
            raise ConfigError(f"unknown config key {'.'.join(keys)!r} in {text!r}")
        node[keys[-1]] = value
    return data


# --------------------------------------------------------------------------------------
# Dicts <-> dataclasses, with type checking
# --------------------------------------------------------------------------------------
def from_dict(cls: type[T], data: Any, where: str = "") -> T:
    """Build dataclass `cls` from a dict, rejecting unknown keys and coercing types."""
    label = where.rstrip(".") or "config"
    if not isinstance(data, dict):
        raise ConfigError(f"{label} must be a mapping, got {data!r}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"unknown key(s) {unknown} in {label}")
    hints = typing.get_type_hints(cls)
    kwargs = {name: _coerce(value, hints[name], f"{where}{name}") for name, value in data.items()}
    return cls(**kwargs)


def _coerce(value: Any, tp: Any, where: str) -> Any:
    """Check (and where safe, convert) `value` against the annotated type `tp`."""
    if dataclasses.is_dataclass(tp):
        return from_dict(tp, value, f"{where}.")
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(tp)
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) != 1:
            raise ConfigError(f"{where}: unsupported union type {tp}")
        return _coerce(value, non_none[0], where)
    if origin is dict:
        key_tp, val_tp = typing.get_args(tp)
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        return {_coerce(k, key_tp, where): _coerce(v, val_tp, f"{where}.{k}") for k, v in value.items()}
    if origin is list:
        (item_tp,) = typing.get_args(tp)
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        return [_coerce(v, item_tp, f"{where}[{i}]") for i, v in enumerate(value)]
    if tp is Any:
        return value
    if tp is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{where}: expected true/false, got {value!r}")
    if tp is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    if tp is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, str):  # YAML 1.1 reads "3e-4" (no dot) as a string
            try:
                return float(value)
            except ValueError:
                pass
        raise ConfigError(f"{where}: expected a number, got {value!r}")
    if tp is str:
        if isinstance(value, str):
            return value
        raise ConfigError(f"{where}: expected a string, got {value!r} (put it in quotes)")
    raise ConfigError(f"{where}: unsupported field type {tp!r}")


def config_to_dict(cfg: Config) -> dict:
    """Plain nested dict of the config (what gets saved and hashed)."""
    return dataclasses.asdict(cfg)


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> Config:
    """Resolve defaults <- YAML file (with `_base_` chain) <- overrides into a `Config`."""
    data = config_to_dict(Config())
    if path is not None:
        data = deep_merge(data, read_yaml(path))
    data = apply_overrides(data, overrides)
    return from_dict(Config, data)


def save_config(cfg: Config, path: str | Path) -> None:
    """Write the resolved config as YAML (temp file, then atomic `os.replace`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)
    os.replace(tmp, path)


def config_hash(cfg: Config, exclude: Iterable[str] = ("seed", "paths")) -> str:
    """10-character SHA-1 of the resolved config without `seed` and `paths`.

    Excluding the seed makes all seeds of one experiment share a hash, which lets the
    results aggregator check that they really ran the same config. Excluding paths makes
    the hash identical on a laptop and on Colab.
    """
    data = {k: v for k, v in config_to_dict(cfg).items() if k not in set(exclude)}
    return sha1_json(data)[:10]


def cli_config(
    argv: list[str] | None = None,
    description: str | None = None,
    default_file: str | Path | None = None,
) -> Config:
    """Parse `[CONFIG.yaml] [key.sub=value ...]` from the command line into a `Config`.

    Arguments containing `=` are overrides; at most one argument may be a YAML path.
    `default_file` is used when no YAML path is given.
    """
    parser = argparse.ArgumentParser(
        description=description,
        epilog="Example: python -m qair.config configs/base.yaml train.lr=1e-3 seed=1",
    )
    parser.add_argument("args", nargs="*", metavar="ARG",
                        help="an optional YAML config file, then key.sub=value overrides")
    args = parser.parse_args(argv).args
    files = [a for a in args if "=" not in a]
    overrides = [a for a in args if "=" in a]
    if len(files) > 1:
        parser.error(f"expected at most one config file, got {files}")
    return load_config(files[0] if files else default_file, overrides)


def main(argv: list[str] | None = None) -> None:
    """Print the resolved config, its hash, the run name and the resolved paths."""
    from qair.paths import resolve_paths  # local import: paths.py imports this module

    cfg = cli_config(argv, description=main.__doc__)
    paths = resolve_paths(cfg.paths, create=False)
    print(yaml.safe_dump(config_to_dict(cfg), sort_keys=False).rstrip())
    print(f"# run_name    : {cfg.run_name}")
    print(f"# config_hash : {config_hash(cfg)}  (excludes seed and paths)")
    for name, value in paths.as_dict().items():
        print(f"# paths.{name:<11}: {value}")


if __name__ == "__main__":
    main()
