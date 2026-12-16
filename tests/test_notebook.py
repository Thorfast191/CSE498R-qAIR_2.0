"""The Colab driver must stay a thin, working driver: its settings cell builds a valid
command for every experiment it offers, and every module it calls exists."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re

import pytest

from qair.config import load_config
from qair.paths import REPO_ROOT

NOTEBOOK = REPO_ROOT / "notebooks" / "colab_driver.ipynb"


def cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def settings_cell() -> str:
    (cell,) = [c for c in cells() if c.startswith("#@title 3. Run settings")]
    return cell


def run_settings(**choices) -> list[str]:
    """Execute the settings cell as Colab would (from the repo root, as after cell 1's
    `%cd`), with shell lines stubbed out and the form values replaced by `choices`;
    return the RUN_ARGS it builds."""
    lines = []
    for line in settings_cell().splitlines():
        name = line.split("=")[0].strip()
        if "#@param" in line and name in choices:
            line = f"{name} = {choices[name]!r}"
        if line.lstrip().startswith("!"):
            line = line[: len(line) - len(line.lstrip())] + "pass"
        lines.append(line)
    namespace: dict = {}
    cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)
        exec("\n".join(lines), namespace)  # noqa: S102 - our own notebook cell
    finally:
        os.chdir(cwd)
    return namespace["RUN_ARGS"]


def experiments_offered() -> list[str]:
    line = next(line for line in settings_cell().splitlines() if line.startswith("experiment ="))
    return ast.literal_eval(re.search(r"#@param (\[.*?\])", line).group(1))


def test_default_selection_is_b1_with_default_settings() -> None:
    args = run_settings(run_now=False)
    assert args[0] == "configs/experiments/B1.yaml"
    cfg = load_config(REPO_ROOT / args[0], args[1:])
    assert cfg.exp_id == "B1" and cfg.run_name.startswith("B1_q6_nfull_e50p10_") and cfg.seed == 0


def test_zhu_experiments_are_offered() -> None:
    assert {"B1", "B2", "B1_zhu", "B2_zhu", "B1_zhu_sym", "B2_zhu_sym"} <= set(experiments_offered())


def test_phase3_experiments_and_benchmark_are_offered() -> None:
    assert {"Q1_circuit", "A5", "A8", "A1", "A7", "A7c", "Q1_dense"} <= set(experiments_offered())
    (bench,) = [c for c in cells() if c.startswith("#@title 7. (Optional) T4 benchmark")]
    assert "!python -m qair.bench {CONFIGS}" in bench
    for name in re.search(r'experiments = "(.*?)"', bench).group(1).split():
        assert (REPO_ROOT / "configs" / "experiments" / f"{name}.yaml").exists(), name


@pytest.mark.parametrize("experiment", experiments_offered())
def test_form_defaults_reproduce_the_experiment_config(experiment: str) -> None:
    """With every field at its default, the form changes nothing: blank fields keep the
    YAML's values (e.g. B1_zhu's 300 epochs, patience off, 12 heads, 2 layers)."""
    args = run_settings(experiment=experiment, run_now=False)
    path = REPO_ROOT / "configs" / "experiments" / f"{experiment}.yaml"
    assert load_config(path, args[1:]) == load_config(path, ["seed=0"])


@pytest.mark.parametrize("experiment", experiments_offered())
def test_every_offered_experiment_resolves(experiment: str) -> None:
    args = run_settings(experiment=experiment, run_now=False, train_subset="1000", patience="off",
                        max_epochs="7", n_layers="3", n_heads="2", max_minutes=30,
                        extra_overrides="train.micro_batch_size=32")
    cfg = load_config(REPO_ROOT / args[0], args[1:])
    assert cfg.exp_id == experiment and cfg.data.train_subset == 1000 and cfg.train.patience == "off"
    assert cfg.train.max_epochs == 7 and (cfg.model.n_layers, cfg.model.n_heads) == (3, 2)
    assert cfg.model.d_model == 2 * 64
    assert cfg.train.max_minutes == 30 and cfg.train.micro_batch_size == 32


def test_setup_cell_saves_under_drive_folder_and_run_group() -> None:
    (setup,) = [c for c in cells() if c.startswith("#@title 1. Setup")]
    assert re.search(r'^DRIVE_FOLDER = "qAIR_2.0"  #@param', setup, re.M)
    assert re.search(r"^RUN_GROUP = .*#@param", setup, re.M)
    assert 'DRIVE_ROOT = f"/content/drive/MyDrive/{DRIVE_FOLDER}/{RUN_GROUP}"' in setup
    assert "os.makedirs(DRIVE_ROOT, exist_ok=True)" in setup
    assert 'os.environ["QAIR_ROOT"] = DRIVE_ROOT' in setup


def test_every_called_module_exists() -> None:
    modules = {m for c in cells() for m in re.findall(r"python -m (qair[\w.]*)", c)}
    assert {"qair.train", "qair.report", "qair.eval", "qair.data.preprocess"} <= modules
    for module in modules:
        assert importlib.util.find_spec(module) is not None, module


def test_settings_cell_explains_settings_through_the_cli() -> None:
    """The summary runs as `python -m qair.config --brief`, never as an in-kernel import:
    `pip install -e .` only reaches a running Colab kernel after a restart, and an
    imported module would go stale after `git pull`."""
    cell = settings_cell()
    assert "!python -m qair.config --brief {ARGS}" in cell
    assert not re.search(r"^\s*(from|import) qair", cell, re.M)
