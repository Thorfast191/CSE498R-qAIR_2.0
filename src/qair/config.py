"""Experiment configuration: dataclasses, YAML loading and command-line overrides.

A config is resolved in three layers, each overriding the one before:

1. the dataclass defaults below (kept equal to `configs/base.yaml`, which a test checks);
2. a YAML file, which may inherit from other YAML files through a `_base_` list
   (paths relative to that file; later bases override earlier ones, the file itself wins);
3. `key.sub=value` overrides from the command line, e.g. `train.lr=1e-3 seed=2`.
   Values are parsed as YAML, so `1e-3`, `true`, `null` and `[1, 2]` work.

Unknown keys and wrongly typed values raise `ConfigError`, so a typo can never be ignored
silently. Usage: `python -m qair.config [--brief] [CONFIG.yaml] [key.sub=value ...]` prints
the resolved config, its hash, the run name and the resolved paths (`--brief`: a short
plain-language summary instead).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import os
import sys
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
DATA_FORMATS = ("text", "symbolic")  # input encodings (applied in qair.data.dataset)
# Stage B synthetic tasks (qair.tasks; CLAUDE.md section 7). Kept equal to qair.tasks by a test
# (not imported here: qair.tasks imports the model code).
SYNTH_TASKS = ("t1", "t3")
SYNTH_FORMATS = ("slots", "tokens")  # one fact per position (D3), or the token robustness check
SYNTH_LAYOUTS = ("random", "blocked")  # blocked: amendment A-5's easier T3 fallback
SYNTH_QUERY_POSITIONS = ("separate", "answer")  # where the query sits (qair.tasks.core.encode)
SLOT_SYMBOLS = ("separate", "shared")  # the object slot's symbol vectors (qair.models.skeleton.GPT)
ACTIVATIONS = ("gelu", "gelu_tanh")  # MLP activation: exact GELU, or GPT-2's tanh approximation
WEIGHT_DECAY_PARAMS = ("matrices", "all")
THINK_STEPS = (0, 2, 4, 8)           # allowed K for latent think steps (CLAUDE.md §6)
N_QUBITS_RANGE = (3, 7)              # d_head = 2**n_qubits
CIRCUIT_LAYERS_RANGE = (1, 8)
EVAL_SPLITS = ("valid", "train")     # "train" = the (sub)set being trained on, for smoke runs
LR_SCHEDULES = ("cosine", "constant")
# Interference-attention settings (CLAUDE.md section 6; qair.layers.quantum_block).
GATE_TYPES = ("circuit", "dense")
ENCODINGS = ("linear", "polar")
READOUTS = ("pauli", "reim")
PAULI_ORDERS = (2, "full")
NORMS = ("born", "softmax")
MIXINGS = ("coherent", "incoherent")
MATCH_TARGETS = ("quantum_gpt",)
QUANTUM_ONLY_SETTINGS = ("encoding", "gate_type", "readout", "pauli_order", "norm", "coeff_phase", "mixing",
                         "use_unitary", "use_phase", "born_head")
# Keys left out of the config hash: they never change what is trained (CLAUDE.md §7).
HASH_EXCLUDE = (
    "seed", "paths", "eval",
    "train.max_minutes", "train.stop_after_steps", "train.log_every",
    "train.micro_batch_size", "train.ckpt_every", "train.wandb",
)
# Keys added after the first runs, left out of the hash while they hold their default
# value, so that adding a setting never renames (and orphans) a run that already exists.
# A default here always means "the behaviour before this key existed".
HASH_OMIT_IF_DEFAULT: dict[str, Any] = {
    "data.train_hops": "all",
    "data.eval_hops": "all",
    "train.lr_schedule": "cosine",
    "data.format": "text",
    "data.reshuffle_each_epoch": False,
    "data.relabel_nodes": False,
    "train.weight_decay_params": "matrices",
    "model.tie_embeddings": False,
    "model.activation": "gelu",
    "model.early_collapse": False,
    "model.match_params_to": None,
    "model.input_slots": 1,
    "model.slot_symbols": "separate",
    "data.task_knobs": {},
    "data.layout": "random",
    "data.query_position": "separate",
    "data.fresh_each_epoch": False,
    "train.max_steps": None,
}
# Model settings a model ignores. They are left out of its run name and config hash, so
# changing them never starts a new run folder (CLAUDE.md §7). n_qubits is used by every
# model and is never left out. Models not listed here keep every setting (the safe side:
# a setting wrongly kept only splits runs, one wrongly dropped would merge them).
UNUSED_MODEL_SETTINGS: dict[str, tuple[str, ...]] = {
    "softmax_gpt": ("circuit_layers", "think_steps", *QUANTUM_ONLY_SETTINGS),
    # Quantum models are never parameter-matched to another. (With the optional Born head,
    # born_head=true, tie_embeddings does not apply either: see `unused_model_settings`.)
    "quantum_gpt": ("match_params_to",),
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
    # Number of reasoning steps ("hops", len(steps)) to keep: "all", one number (4) or an
    # inclusive range ("3-4"). train_hops filters the training split (before train_subset).
    # eval_hops picks the hops evaluated on valid/test, reported in two blocks: hops that
    # were trained on (in-distribution: model selection and the headline number) and hops
    # that were not (held out, e.g. 5-6 after training on 3-4: length generalisation).
    train_hops: int | str = "all"
    eval_hops: int | str = "all"
    # Input encoding (not to be confused with `fmt`, the target format). "text": the
    # ProsQA sentences. "symbolic": the compact graph encoding of Zhu et al. (2025), built
    # from the cached graph: node ids, an edge list and [Q]/[R] markers (qair.data.symbolic).
    format: str = "text"
    # Symbolic only. Re-draw the edge order, the candidate order and the chain-of-thought
    # path (one of the shortest paths) every epoch, as a pure function of (seed, epoch,
    # example). Evaluation always uses one fixed layout per example.
    reshuffle_each_epoch: bool = False
    # Symbolic only. Give the nodes random ids instead of their ProsQA index (which follows
    # the graph's order and leaks the answer: "larger id" scores about 58%).
    relabel_nodes: bool = False
    # Stage B synthetic tasks only (data.name t1 / t3). Generator knobs passed to the task's
    # `generate` (e.g. {n_extra: 6} for T3); the key "strata" replaces the in-distribution
    # strata (T1's knob P). The layout: "random", or "blocked" (amendment A-5).
    task_knobs: dict[str, Any] = field(default_factory=dict)
    layout: str = "random"
    # Stage B: "separate" (pre-registered: the query before the candidates, the answer read at
    # an <ans> item) or "answer" (the query last, the answer read at the query; 2026-12-17).
    query_position: str = "separate"
    # Stage B diagnostic (2026-12-17): new training problems every epoch (N = train_subset per
    # epoch, none equal to an evaluation problem), so nothing can be memorised.
    fresh_each_epoch: bool = False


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
    tie_embeddings: bool = False   # output head = input embedding matrix (no bias), as in GPT-2
    activation: str = "gelu"       # MLP activation: "gelu" (exact) or "gelu_tanh" (GPT-2's)
    input_slots: int = 1           # 1: token ids; 3: one (subject, relation, object) item per position
                                   # (Stage B synthetic tasks, decision D3)
    slot_symbols: str = "separate" # input_slots=3: the object slot's own table (separate), or the
                                   # subject table through a fixed random rotation (shared)
    circuit_layers: int = 4        # circuit gates only (Phase 3)
    think_steps: int = 0           # latent think steps K (Phase 3b); 0 for the baselines
    # Interference attention (quantum_gpt; CLAUDE.md section 6). The defaults are the main
    # model, Q1-circuit. softmax_gpt ignores all of them except early_collapse (A7c).
    encoding: str = "linear"       # linear: psi = unit(W_r x + i W_i x) (amendment A-1, 2026-12-13) |
                                   # polar: softplus magnitudes, pi*tanh phases (failed the pre-flight)
    gate_type: str = "circuit"     # circuit (Q1-circuit) | dense (Q1-dense)
    readout: str = "pauli"         # pauli (Z_i, Z_iZ_j, ||psi||^2 per head) | reim ([Re, Im], P3)
    pauli_order: int | str = 2     # 2 | "full" (all 2^n Z-strings; a diagnostic flag)
    norm: str = "born"             # born | softmax (A3)
    coeff_phase: bool = True       # false: A1, coefficients |a| (Born(|a|))
    mixing: str = "coherent"       # coherent (superposition) | incoherent (A8, mixture: no interference)
    early_collapse: bool = False   # A7 (quantum) / A7c (softmax): top-1 collapse per head, straight-through
    use_unitary: bool = True       # false: A2 (dense gates only)
    use_phase: bool = True         # false: real encoding only (kept in code, not in the matrix)
    born_head: bool = False        # false: the softmax baseline's own head (tied with tie_embeddings), for
                                   # every model (decision D2, 2026-12-13); true: the Born-rule head (P3)
    # "quantum_gpt": resize the MLP so the real-DOF count matches Q1-circuit at the same shape
    # (A5, A7c; qair.models.registry). Needs mlp_hidden: null.
    match_params_to: str | None = None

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
    warmup_steps: int = 500          # linear warmup (0 = none), for either schedule
    lr_schedule: str = "cosine"      # "cosine": decay to min_lr_ratio * lr; "constant": flat
    min_lr_ratio: float = 0.1        # cosine only: decays to this fraction of lr
    weight_decay: float = 0.1
    weight_decay_params: str = "matrices"  # "matrices": weight matrices and embeddings; "all"
    batch_size: int = 64             # effective batch, the same for every model
    micro_batch_size: int | None = None  # None = batch_size; smaller -> gradient accumulation
    grad_clip: float | None = 1.0    # max gradient norm; null = no clipping (norm still logged)
    max_epochs: int = 50
    max_steps: int | None = None     # also stop (completed) at this many optimizer steps (Stage B: 20k)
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
    # Stage B only: the splits evaluated once with best.pt at the end of a run. Calibration
    # runs use [valid], so the test sets are never looked at before the main runs.
    final_splits: list[str] = field(default_factory=lambda: ["valid", "test", "ood"])
    # Stage B only: at every in-training evaluation, also evaluate this many training problems
    # (the first ones, in their stored layout) and log their accuracy next to valid's, so
    # memorisation shows directly. 0 = off.
    track_train: int = 0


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
        budget = f"st{t.max_steps}" if t.max_steps is not None else f"e{t.max_epochs}"
        settings = f"{model_part}_n{self.data.train_subset}_{budget}p{t.patience}"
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
def parse_hops(spec: int | str) -> frozenset[int] | None:
    """The set of reasoning-step counts a `data.*_hops` setting keeps; None means all.

    Accepted: "all", one number (4 or "4"), or an inclusive range "lo-hi" ("3-4").

    Raises:
        ValueError: for anything else, a range with lo > hi, or a count below 1.
    """
    if spec == "all":
        return None
    text = str(spec).strip()
    lo, sep, hi = text.partition("-")
    try:
        lo_n = int(lo)
        hi_n = int(hi) if sep else lo_n
    except ValueError:
        raise ValueError(f"hops must be 'all', a number or a range like '3-4', got {spec!r}") from None
    if isinstance(spec, bool) or lo_n < 1 or hi_n < lo_n:
        raise ValueError(f"hops must be 'all', a number >= 1 or a range lo-hi with 1 <= lo <= hi, got {spec!r}")
    return frozenset(range(lo_n, hi_n + 1))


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
    errors += _interference_errors(m)
    if isinstance(d.train_subset, str) and d.train_subset != "full":
        errors.append(f"data.train_subset must be 'full' or a positive integer, got {d.train_subset!r}")
    if isinstance(d.train_subset, int) and d.train_subset < 1:
        errors.append(f"data.train_subset must be >= 1, got {d.train_subset}")
    if d.fmt not in FORMATS:
        errors.append(f"data.fmt must be one of {FORMATS}, got {d.fmt!r}")
    hops: dict[str, frozenset[int] | None] = {}
    for key in ("train_hops", "eval_hops"):
        try:
            hops[key] = parse_hops(getattr(d, key))
        except ValueError as err:
            errors.append(f"data.{key}: {err}")
    if d.name in SYNTH_TASKS:
        errors += _synthetic_errors(cfg)
    elif d.format not in DATA_FORMATS:
        errors.append(f"data.format must be one of {DATA_FORMATS}, got {d.format!r}")
    elif d.format != "symbolic" and (d.reshuffle_each_epoch or d.relabel_nodes):
        errors.append("data.reshuffle_each_epoch and data.relabel_nodes need data.format=symbolic")
    if d.name not in SYNTH_TASKS and (d.task_knobs or d.layout != "random" or d.query_position != "separate"
                                      or d.fresh_each_epoch or cfg.eval.track_train):
        errors.append("data.task_knobs, data.layout, data.query_position, data.fresh_each_epoch and "
                      "eval.track_train are for the Stage B tasks (data.name t1 or t3)")
    if not isinstance(cfg.eval.track_train, int) or cfg.eval.track_train < 0:
        errors.append(f"eval.track_train must be an integer >= 0, got {cfg.eval.track_train!r}")
    if m.activation not in ACTIVATIONS:
        errors.append(f"model.activation must be one of {ACTIVATIONS}, got {m.activation!r}")
    if not 0 <= m.dropout < 1:
        errors.append(f"model.dropout must be in [0, 1), got {m.dropout}")
    if t.grad_clip is not None and not t.grad_clip > 0:
        errors.append(f"train.grad_clip must be > 0 or null (no clipping), got {t.grad_clip}")
    if t.weight_decay_params not in WEIGHT_DECAY_PARAMS:
        errors.append(f"train.weight_decay_params must be one of {WEIGHT_DECAY_PARAMS}, "
                      f"got {t.weight_decay_params!r}")
    if hops.get("train_hops") and hops.get("eval_hops") and not hops["train_hops"] & hops["eval_hops"]:
        errors.append(f"data.eval_hops {d.eval_hops!r} shares no hops with data.train_hops {d.train_hops!r}, "
                      "so there is no in-distribution validation set for model selection")
    if t.max_epochs < 1:
        errors.append(f"train.max_epochs must be >= 1, got {t.max_epochs}")
    if t.max_steps is not None and t.max_steps < 1:
        errors.append(f"train.max_steps must be >= 1 or null, got {t.max_steps}")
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
    if t.lr_schedule not in LR_SCHEDULES:
        errors.append(f"train.lr_schedule must be one of {LR_SCHEDULES}, got {t.lr_schedule!r}")
    if t.lr < 0 or t.weight_decay < 0 or t.warmup_steps < 0:
        errors.append("train.lr, train.weight_decay and train.warmup_steps must be >= 0")
    if not 0 <= t.min_lr_ratio <= 1:
        errors.append(f"train.min_lr_ratio must be in [0, 1], got {t.min_lr_ratio}")
    if cfg.eval.split not in ("train", "valid", "test"):
        errors.append(f"eval.split must be train, valid or test, got {cfg.eval.split!r}")
    if not cfg.eval.final_splits or not set(cfg.eval.final_splits) <= {"valid", "test", "ood"}:
        errors.append(f"eval.final_splits must be a non-empty subset of valid, test, ood, got {cfg.eval.final_splits}")
    if any(k < 1 for k in cfg.eval.shots) or cfg.eval.shot_repeats < 1:
        errors.append("eval.shots and eval.shot_repeats must be >= 1")
    if errors:
        raise ConfigError("invalid settings:\n  - " + "\n  - ".join(errors))


def _synthetic_errors(cfg: Config) -> list[str]:
    """Checks for the Stage B synthetic tasks (data.name t1 / t3)."""
    d, m = cfg.data, cfg.model
    errors = []
    if d.format not in SYNTH_FORMATS:
        errors.append(f"data.format must be one of {SYNTH_FORMATS} for data.name={d.name}, got {d.format!r}")
    elif (d.format == "slots") != (m.input_slots == 3):
        errors.append("data.format=slots needs model.input_slots=3, and data.format=tokens model.input_slots=1")
    if d.layout not in SYNTH_LAYOUTS:
        errors.append(f"data.layout must be one of {SYNTH_LAYOUTS}, got {d.layout!r}")
    if d.query_position not in SYNTH_QUERY_POSITIONS:
        errors.append(f"data.query_position must be one of {SYNTH_QUERY_POSITIONS}, got {d.query_position!r}")
    if d.relabel_nodes or d.fmt != "no_cot" or d.train_hops != "all" or d.eval_hops != "all":
        errors.append("data.relabel_nodes, data.fmt, data.train_hops and data.eval_hops are ProsQA "
                      "settings: keep their defaults for the Stage B tasks")
    strata = d.task_knobs.get("strata")
    if strata is not None and (not isinstance(strata, list) or not strata
                               or not all(isinstance(x, int) and x >= 0 for x in strata)):
        errors.append(f"data.task_knobs.strata must be a non-empty list of integers, got {strata!r}")
    return errors


def _interference_errors(m: ModelConfig) -> list[str]:
    """Value checks of the interference-attention settings and of parameter matching."""
    errors = [f"model.{key} must be one of {allowed}, got {getattr(m, key)!r}"
              for key, allowed in (("encoding", ENCODINGS), ("gate_type", GATE_TYPES), ("readout", READOUTS),
                                   ("norm", NORMS),
                                   ("mixing", MIXINGS), ("pauli_order", PAULI_ORDERS))
              if getattr(m, key) not in allowed]
    if m.name == "quantum_gpt":
        if not m.use_unitary and m.gate_type != "dense":
            errors.append("model.use_unitary=false needs model.gate_type=dense (circuits are unitary)")
        if not m.coeff_phase and m.norm != "born":
            errors.append("model.coeff_phase=false needs model.norm=born (softmax weights are already real)")
        if m.mixing == "incoherent" and (m.readout != "pauli" or m.early_collapse):
            errors.append("model.mixing=incoherent needs model.readout=pauli and no early collapse")
    if m.input_slots not in (1, 3):
        errors.append(f"model.input_slots must be 1 or 3, got {m.input_slots!r}")
    if m.slot_symbols not in SLOT_SYMBOLS:
        errors.append(f"model.slot_symbols must be one of {SLOT_SYMBOLS}, got {m.slot_symbols!r}")
    elif m.slot_symbols != "separate" and m.input_slots != 3:
        errors.append("model.slot_symbols=shared needs model.input_slots=3")
    if m.match_params_to is not None:
        if m.match_params_to not in MATCH_TARGETS:
            errors.append(f"model.match_params_to must be one of {MATCH_TARGETS} or null, got {m.match_params_to!r}")
        if m.name != "softmax_gpt" or m.mlp_hidden is not None:
            errors.append("model.match_params_to is for softmax_gpt with model.mlp_hidden: null "
                          "(the width is computed when the model is built)")
    return errors


def attention_summary(m: ModelConfig) -> str:
    """One line naming the attention block and head of a model config."""
    if m.name != "quantum_gpt":
        parts = ["softmax attention"]
        if m.early_collapse:
            parts.append("top-1 collapse per head (A7c)")
        if m.match_params_to:
            parts.append(f"MLP width matched to {m.match_params_to}'s real parameters")
        return ", ".join(parts)
    if m.gate_type == "circuit":
        gates = f"circuit gates ({m.circuit_layers} layers)"
    else:
        gates = "dense unitary gates" if m.use_unitary else "dense non-unitary gates"
    readout = "[Re, Im] readout" if m.readout == "reim" else (
        "Pauli readout (Z, ZZ, norm)" if m.pauli_order == 2 else "Pauli readout (all Z-strings)")
    parts = [f"{m.encoding} encoding", gates, "Born norm" if m.norm == "born" else "softmax norm",
             "complex coefficients" if m.coeff_phase else "coefficients |a|",
             "superposition (coherent)" if m.mixing == "coherent" else "mixture (incoherent: no interference)",
             readout]
    if m.early_collapse:
        parts.append("top-1 collapse per head (A7)")
    parts.append("Born head" if m.born_head else
                 "softmax head" + (" (tied)" if m.tie_embeddings else ""))
    return "interference attention: " + ", ".join(parts)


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
    """The `model.*` settings this model ignores (see `UNUSED_MODEL_SETTINGS`). A quantum
    model with the Born head (born_head=true) also ignores tie_embeddings: the Born head
    cannot share the real token embedding."""
    unused = UNUSED_MODEL_SETTINGS.get(model.name, ())
    if model.name == "quantum_gpt" and model.born_head:
        unused = ("tie_embeddings", *unused)
    return unused


def config_hash(cfg: Config, exclude: Iterable[str] = HASH_EXCLUDE) -> str:
    """10-character SHA-1 of everything in the config that changes what is trained.

    Left out (`HASH_EXCLUDE`, dotted keys): the seed, so all seeds of one experiment share
    a hash and the aggregator can check they ran the same config; paths, so the hash is
    the same on a laptop and on Colab; evaluation and session-only settings, so changing
    them never orphans a half-finished run. Model settings the model ignores
    (`unused_model_settings`, e.g. circuit_layers for softmax_gpt) are always left out too,
    and so are keys added after the first runs while they hold their default value
    (`HASH_OMIT_IF_DEFAULT`), so existing runs keep their names.
    """
    data = config_to_dict(cfg)
    exclude = (*exclude, *(f"model.{key}" for key in unused_model_settings(cfg.model)))
    for key in exclude:
        _pop(data, key)
    for key, default in HASH_OMIT_IF_DEFAULT.items():
        _pop(data, key, only_if=default)
    return sha1_json(data)[:10]


_MISSING = object()


def _pop(data: dict, dotted: str, only_if: Any = _MISSING) -> bool:
    """Remove `dotted` (e.g. "train.lr") from nested `data`; with `only_if`, only when the
    value equals it. Returns True if a value was removed."""
    *parents, last = dotted.split(".")
    node = data
    for parent in parents:
        node = node.get(parent, {})
    if last not in node or (only_if is not _MISSING and node[last] != only_if):
        return False
    del node[last]
    return True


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


def describe(cfg: Config) -> str:
    """A short, plain-language summary of what a config trains (printed by the notebook)."""
    m, t, d = cfg.model, cfg.train, cfg.data
    if m.name == "softmax_gpt":
        what = f"standard softmax transformer, no qubits; size n={m.n_qubits} -> head {m.d_head}"
    else:
        what = (f"quantum-inspired model (classically simulated); n={m.n_qubits} qubits per head "
                f"({m.d_head} amplitudes)")
    tied = m.tie_embeddings and "tie_embeddings" not in unused_model_settings(m)
    extras = [f"dropout {m.dropout:g}"] + (["tied head"] if tied else []) + \
        (["tanh GELU"] if m.activation == "gelu_tanh" else [])
    layout = (", re-laid out every epoch" if d.reshuffle_each_epoch else "") + \
        (", random node ids" if d.relabel_nodes else "")
    clip = "off" if t.grad_clip is None else f"{t.grad_clip:g}"
    return "\n".join([
        f"{cfg.exp_id}: {what}",
        f"  width {m.d_model} = {m.n_heads} heads x {m.d_head}, {m.n_layers} layers, {', '.join(extras)}",
        f"  {attention_summary(m)}",
        f"  lr {t.lr:g} {t.lr_schedule} (warmup {t.warmup_steps}), batch {t.batch_size}, "
        f"betas {tuple(t.betas)}, weight decay {t.weight_decay:g} ({t.weight_decay_params}), grad clip {clip}",
        f"  {t.max_epochs} epochs, patience {t.patience}",
        f"  data {d.format} {d.fmt}{layout}, train subset {d.train_subset}, train hops {d.train_hops}, "
        f"eval hops {d.eval_hops}",
        f"  run name: {cfg.run_name}",
    ])


def main(argv: list[str] | None = None) -> None:
    """Print the resolved config, its hash, the run name and the resolved paths.

    With `--brief`, print only the short summary of `describe` (used by the Colab driver).
    """
    from qair.paths import resolve_paths  # local import: paths.py imports this module

    argv = sys.argv[1:] if argv is None else list(argv)
    brief = "--brief" in argv
    cfg = cli_config([a for a in argv if a != "--brief"], description=main.__doc__)
    if brief:
        print(describe(cfg))
        return
    paths = resolve_paths(cfg.paths, create=False)
    print(yaml.safe_dump(config_to_dict(cfg), sort_keys=False).rstrip())
    print(f"# run_name    : {cfg.run_name}")
    print(f"# config_hash : {config_hash(cfg)}  (excludes seed, paths, eval, session-only keys and model settings the model ignores)")
    for name, value in paths.as_dict().items():
        print(f"# paths.{name:<11}: {value}")


if __name__ == "__main__":
    main()
