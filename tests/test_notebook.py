"""The Colab driver must stay a thin, working driver: its settings cell builds a valid
command for every experiment it offers, and every module it calls exists."""
from __future__ import annotations

import ast
import importlib.util
import json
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
    """Execute the settings cell as Colab would, with shell lines stubbed out and the form
    values replaced by `choices`; return the RUN_ARGS it builds."""
    lines = []
    for line in settings_cell().splitlines():
        name = line.split("=")[0].strip()
        if "#@param" in line and name in choices:
            line = f"{name} = {choices[name]!r}"
        if line.lstrip().startswith("!"):
            line = line[: len(line) - len(line.lstrip())] + "pass"
        lines.append(line)
    namespace: dict = {}
    exec("\n".join(lines), namespace)  # noqa: S102 - our own notebook cell
    return namespace["RUN_ARGS"]


def experiments_offered() -> list[str]:
    line = next(line for line in settings_cell().splitlines() if line.startswith("experiment ="))
    return ast.literal_eval(re.search(r"#@param (\[.*?\])", line).group(1))


def test_default_selection_is_b1_with_default_settings() -> None:
    args = run_settings(run_now=False)
    assert args[0] == "configs/experiments/B1.yaml"
    cfg = load_config(REPO_ROOT / args[0], args[1:])
    assert cfg.exp_id == "B1" and cfg.run_name.startswith("B1_q6_nfull_e50p10_") and cfg.seed == 0
    assert cfg == load_config(REPO_ROOT / args[0], ["seed=0"])   # the form defaults change nothing


@pytest.mark.parametrize("experiment", experiments_offered())
def test_every_offered_experiment_resolves(experiment: str) -> None:
    args = run_settings(experiment=experiment, run_now=False, train_subset="1000", patience="off",
                        max_minutes=30, extra_overrides="train.micro_batch_size=32")
    cfg = load_config(REPO_ROOT / args[0], args[1:])
    assert cfg.exp_id == experiment and cfg.data.train_subset == 1000 and cfg.train.patience == "off"
    assert cfg.train.max_minutes == 30 and cfg.train.micro_batch_size == 32


def test_every_called_module_exists() -> None:
    modules = {m for c in cells() for m in re.findall(r"python -m (qair[\w.]*)", c)}
    assert {"qair.train", "qair.report", "qair.eval", "qair.data.preprocess"} <= modules
    for module in modules:
        assert importlib.util.find_spec(module) is not None, module
