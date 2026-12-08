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
FORMATS = ("no_cot", "cot")          # target formats (applied in qair.data.dataset)
THINK_STEPS = (0, 2, 4, 8)           # allowed K for latent think steps (CLAUDE.md §6)
N_QUBITS_RANGE = (3, 7)              # d_head = 2**n_qubits
CIRCUIT_LAYERS_RANGE = (1, 8)
EVAL_SPLITS = ("valid", "train")     # "train" = the (sub)set being trained on, for smoke runs
# Keys left out of the config hash: they never change what is trained (CLAUDE.md §7).
HASH_EXCLUDE = (
    "seed", "paths", "eval",
    "train.max_minutes", "train.stop_after_steps", "train.log_every",
    "train.micro_batch_size", "train.ckpt_every", "train.wandb",
)
# Model settings a model ignores. They are left out of its run name and config hash, so
# changing them never starts a new run folder (CLAUDE.md §7). n_qubits is used by every
# model and is never left out. Models not listed here keep every setting (the safe side:
# a setting wrongly kept only splits runs, one wrongly dropped would merge them).
UNUSED_MODEL_SETTINGS: dict[str, tuple[str, ...]] = {
    "softmax_gpt": ("circuit_layers", "think_steps"),
}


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
    # "full", or an integer: a subset of train stratified by number of steps, drawn with a
    # fixed seed so every run and every seed sees the same subset. Valid/test stay full.
    train_subset: int | str = "full"


@dataclass
class ModelConfig:
    """Architecture settings shared by all models.

    The width is set through `n_qubits` for every model (baselines included), so all
    comparisons stay matched: d_head = 2**n_qubits and d_model = n_heads * d_head.
    """

    name: str = "softmax_gpt"
    n_qubits: int = 6
    n_heads: int = 4
    n_layers: int = 4
    max_len: int = 512
    mlp_hidden: int | None = None  # None -> 4 * d_model (A5 resizes it to match parameters)
    dropout: float = 0.0
    circuit_layers: int = 4        # circuit gates only (Phase 3)
    think_steps: int = 0           # latent think steps K (Phase 3); 0 for the baselines

    @property
    def d_head(self) -> int:
        return 2 ** self.n_qubits

    @property
    def d_model(self) -> int:
        return self.n_heads * self.d_head


@dataclass
class TrainConfig:
    """Optimisation and run-control settings (CLAUDE.md section 7 defaults)."""

    lr: float = 3e-4
    betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    warmup_steps: int = 500
    min_lr_ratio: float = 0.1        # cosine decays to this fraction of lr
    weight_decay: float = 0.1        # on weight matrices and embeddings only
    batch_size: int = 64             # effective batch, the same for every model
    micro_batch_size: int | None = None  # None = batch_size; smaller -> gradient accumulation
    grad_clip: float = 1.0
    max_epochs: int = 50
    # Evaluations without improvement, or "off". YAML 1.1 reads a bare `off` as false, so
    # false is accepted too and normalised to "off" (`__post_init__`).
    patience: int | str | bool = 10
    eval_every: int | None = None    # steps; None = at the end of every epoch
    ckpt_every: int | None = None    # steps; None = at the end of every epoch
    eval_split: str = "valid"        # "train" evaluates on the training (sub)set (smoke runs)
    target_acc: float | None = None  # stop as soon as eval accuracy reaches this
    amp: bool = True                 # fp16 autocast + GradScaler (CUDA only)
    log_every: int = 10
    max_minutes: float | None = None     # checkpoint and exit after this much wall time
    stop_after_steps: int | None = None  # checkpoint and exit at this global step
    wandb: bool = False

    def __post_init__(self) -> None:
        if self.patience is False:
            self.patience = "off"


@dataclass
class EvalConfig:
    """Evaluation settings (they never change what is trained, so they are not hashed)."""

    split: str = "test"          # split used by `python -m qair.eval`: train | valid | test
    batch_size: int = 64
    max_cot_tokens: int = 128    # force </cot> after this many generated tokens
    max_answer_tokens: int = 16  # greedy exact-match generation budget
    shots: list[int] = field(default_factory=lambda: [1, 10, 100, 1000])
    shot_repeats: int = 5


@dataclass
class Config:
    """A fully resolved experiment configuration."""

    exp_id: str = "debug"
    seed: int = 0
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def run_name(self) -> str:
        """Checkpoint/results folder name: the user-adjustable settings the model uses, a
        short config hash (for everything else that changes training) and the seed, e.g.
        `B1_q6_nfull_e50p10_3fa2c1_s0` (softmax: no circuit layers or think steps) or
        `Q1_q6c4k0_nfull_e50p10_9b0e47_s0`."""
        m, t = self.model, self.train
        unused = unused_model_settings(m)
        model_part = f"q{m.n_qubits}"
        if "circuit_layers" not in unused:
            model_part += f"c{m.circuit_layers}"
        if "think_steps" not in unused:
            model_part += f"k{m.think_steps}"
        settings = f"{model_part}_n{self.data.train_subset}_e{t.max_epochs}p{t.patience}"
        return f"{self.exp_id}_{settings}_{config_hash(self)[:6]}_s{self.seed}"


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
        for option in (a for a in args if a is not type(None)):  # first matching type wins
            try:
                return _coerce(value, option, where)
            except ConfigError:
                continue
        raise ConfigError(f"{where}: {value!r} is not a valid {tp}")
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
def validate(cfg: Config) -> None:
    """Check the value ranges of the user-adjustable settings (CLAUDE.md section 7).

    Raises:
        ConfigError: listing every invalid setting at once.
    """
    m, t, d = cfg.model, cfg.train, cfg.data
    errors: list[str] = []
    if not cfg.exp_id or not all(c.isalnum() or c in "-_." for c in cfg.exp_id):
        errors.append(f"exp_id {cfg.exp_id!r} may only use letters, digits, '-', '_' and '.'")
    if cfg.seed < 0:
        errors.append(f"seed must be >= 0, got {cfg.seed}")
    if not N_QUBITS_RANGE[0] <= m.n_qubits <= N_QUBITS_RANGE[1]:
        errors.append(f"model.n_qubits must be in {N_QUBITS_RANGE[0]}..{N_QUBITS_RANGE[1]}, got {m.n_qubits}")
    if not CIRCUIT_LAYERS_RANGE[0] <= m.circuit_layers <= CIRCUIT_LAYERS_RANGE[1]:
        errors.append(f"model.circuit_layers must be in {CIRCUIT_LAYERS_RANGE[0]}..{CIRCUIT_LAYERS_RANGE[1]}, "
                      f"got {m.circuit_layers}")
    if m.think_steps not in THINK_STEPS:
        errors.append(f"model.think_steps must be one of {THINK_STEPS}, got {m.think_steps}")
    elif m.think_steps and m.name == "softmax_gpt":
        errors.append("model.think_steps must be 0 for softmax_gpt (latent think steps are a "
                      "quantum-model feature, Phase 3)")
    if m.n_heads < 1 or m.n_layers < 1:
        errors.append("model.n_heads and model.n_layers must be >= 1")
    if isinstance(d.train_subset, str) and d.train_subset != "full":
        errors.append(f"data.train_subset must be 'full' or a positive integer, got {d.train_subset!r}")
    if isinstance(d.train_subset, int) and d.train_subset < 1:
        errors.append(f"data.train_subset must be >= 1, got {d.train_subset}")
    if d.fmt not in FORMATS:
        errors.append(f"data.fmt must be one of {FORMATS}, got {d.fmt!r}")
    if t.max_epochs < 1:
        errors.append(f"train.max_epochs must be >= 1, got {t.max_epochs}")
    if t.patience is True or (isinstance(t.patience, str) and t.patience != "off"):
        errors.append(f"train.patience must be 'off' or a positive integer, got {t.patience!r}")
    elif isinstance(t.patience, int) and not isinstance(t.patience, bool) and t.patience < 1:
        errors.append(f"train.patience must be >= 1, got {t.patience}")
    if t.eval_split not in EVAL_SPLITS:
        errors.append(f"train.eval_split must be one of {EVAL_SPLITS}, got {t.eval_split!r}")
    if t.batch_size < 1 or (t.micro_batch_size is not None and not 1 <= t.micro_batch_size <= t.batch_size):
        errors.append("need train.batch_size >= 1 and 1 <= train.micro_batch_size <= batch_size")
    if len(t.betas) != 2:
        errors.append(f"train.betas must have two values, got {t.betas}")
    if cfg.eval.split not in ("train", "valid", "test"):
        errors.append(f"eval.split must be train, valid or test, got {cfg.eval.split!r}")
    if any(k < 1 for k in cfg.eval.shots) or cfg.eval.shot_repeats < 1:
        errors.append("eval.shots and eval.shot_repeats must be >= 1")
    if errors:
        raise ConfigError("invalid settings:\n  - " + "\n  - ".join(errors))


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> Config:
    """Resolve defaults <- YAML file (with `_base_` chain) <- overrides into a validated
    `Config`."""
    data = config_to_dict(Config())
    if path is not None:
        data = deep_merge(data, read_yaml(path))
    data = apply_overrides(data, overrides)
    cfg = from_dict(Config, data)
    validate(cfg)
    return cfg


def save_config(cfg: Config, path: str | Path) -> None:
    """Write the resolved config as YAML (temp file, then atomic `os.replace`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)
    os.replace(tmp, path)


def unused_model_settings(model: ModelConfig) -> tuple[str, ...]:
    """The `model.*` settings this model ignores (see `UNUSED_MODEL_SETTINGS`)."""
    return UNUSED_MODEL_SETTINGS.get(model.name, ())


def config_hash(cfg: Config, exclude: Iterable[str] = HASH_EXCLUDE) -> str:
    """10-character SHA-1 of everything in the config that changes what is trained.

    Left out (`HASH_EXCLUDE`, dotted keys): the seed, so all seeds of one experiment share
    a hash and the aggregator can check they ran the same config; paths, so the hash is
    the same on a laptop and on Colab; evaluation and session-only settings, so changing
    them never orphans a half-finished run. Model settings the model ignores
    (`unused_model_settings`, e.g. circuit_layers for softmax_gpt) are always left out too.
    """
    data = config_to_dict(cfg)
    exclude = (*exclude, *(f"model.{key}" for key in unused_model_settings(cfg.model)))
    for key in exclude:
        *parents, last = key.split(".")
        node = data
        for parent in parents:
            node = node.get(parent, {})
        node.pop(last, None)
    return sha1_json(data)[:10]


def cli_config(
    argv: list[str] | None = None,
    description: str | None = None,
    default_file: str | Path | None = None,
    require_file: bool = False,
) -> Config:
    """Parse `[CONFIG.yaml] [key.sub=value ...]` from the command line into a `Config`.

    Arguments containing `=` are overrides; at most one argument may be a YAML path.
    `default_file` is used when no YAML path is given; `require_file` makes the path
    mandatory instead (training must always name its experiment).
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
    if require_file and not files:
        parser.error("give an experiment config, e.g. configs/experiments/B1.yaml")
    return load_config(files[0] if files else default_file, overrides)


def main(argv: list[str] | None = None) -> None:
    """Print the resolved config, its hash, the run name and the resolved paths."""
    from qair.paths import resolve_paths  # local import: paths.py imports this module

    cfg = cli_config(argv, description=main.__doc__)
    paths = resolve_paths(cfg.paths, create=False)
    print(yaml.safe_dump(config_to_dict(cfg), sort_keys=False).rstrip())
    print(f"# run_name    : {cfg.run_name}")
    print(f"# config_hash : {config_hash(cfg)}  (excludes seed, paths, eval, session-only keys and model settings the model ignores)")
    for name, value in paths.as_dict().items():
        print(f"# paths.{name:<11}: {value}")


if __name__ == "__main__":
    main()
