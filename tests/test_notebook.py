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


# ------------------------------------------------------------------- Stage B calibration (A5)
def stage_b_cell(number: int) -> str:
    (cell,) = [c for c in cells() if c.startswith(f"#@title {number}. ")]
    return cell


def calibration_args(run_group: str = "Stage_B_calibration_01", **choices) -> str:
    """Execute cell 8 as Colab would (shell lines stubbed, form values replaced by `choices`,
    cell 1's RUN_GROUP given); return the CALIBRATION_ARGS it builds."""
    lines = []
    for line in stage_b_cell(8).splitlines():
        name = line.split("=")[0].strip()
        if "#@param" in line and name in choices:
            line = f"{name} = {choices[name]!r}"
        if line.lstrip().startswith("!"):
            line = line[: len(line) - len(line.lstrip())] + "pass"
        lines.append(line)
    namespace: dict = {"RUN_GROUP": run_group}
    exec("\n".join(lines), namespace)  # noqa: S102 - our own notebook cell
    return namespace["CALIBRATION_ARGS"]


def test_stage_b_calibration_section_runs_the_kaggle_steps_under_the_run_group() -> None:
    """Cells 8-12: settings and plan, the GPU smoke run (local disk), the A5 benchmark, the
    calibration runs and the report, all through `python -m`; nothing is zipped."""
    assert 'RUN_GROUP = "Zhu_Run_01"  #@param ["Stage_B_calibration_01", ' in stage_b_cell(1)
    assert re.search(r'^CALIBRATION_SET = \[\]  #@param \{type:"raw"\}$', stage_b_cell(8), re.M)
    assert re.search(r'^CALIBRATION_TASKS = "t1 t3"  #@param', stage_b_cell(8), re.M)
    assert "!python -m qair.tasks.calibrate plan {CALIBRATION_ARGS}" in stage_b_cell(8)
    assert ("!QAIR_ROOT=/content/qair_smoke python -m qair.train configs/experiments/stage_b/smoke_t3.yaml"
            in stage_b_cell(9))
    assert ("!python -m qair.bench configs/experiments/stage_b/A5_t3.yaml configs/experiments/stage_b/A5_t1.yaml "
            "--set seed=900" in stage_b_cell(10))
    assert stage_b_cell(11).rstrip().endswith("!python -m qair.tasks.calibrate run {CALIBRATION_ARGS}")
    assert stage_b_cell(12).rstrip().endswith("!python -m qair.tasks.calibrate report {CALIBRATION_ARGS}")
    source = "\n".join(cells())
    assert "make_archive" not in source and "QAIR_ROOT=" not in source.replace("QAIR_ROOT=/content/qair_smoke", "")
    for path in re.findall(r"(configs/\S+\.yaml)", source):
        if "{" not in path:
            assert (REPO_ROOT / path).exists(), path


def test_stage_b_settings_give_the_twelve_runs_by_default_and_scope_a_recalibration() -> None:
    import shlex

    from qair.tasks import calibrate

    def planned(args: str) -> list:
        parsed = calibrate.parser().parse_args(["plan", *shlex.split(args)])
        return calibrate.plan(parsed.task, parsed.set)

    default = planned(calibration_args())
    assert len(default) == 12 and {c.data.name for c in default} == {"t1", "t3"}
    assert [c.run_name for c in default] == [c.run_name for c in calibrate.plan(["t1", "t3"], [])]
    again = planned(calibration_args(CALIBRATION_TASKS="t3", CALIBRATION_SET=["data.task_knobs={n_extra: 6}"]))
    assert len(again) == 6 and all(c.data.name == "t3" and c.data.task_knobs == {"n_extra": 6} for c in again)
    blocked = planned(calibration_args(CALIBRATION_TASKS="t3", CALIBRATION_SET=["data.layout=blocked"]))
    assert all(c.data.layout == "blocked" for c in blocked)


def test_stage_b_settings_refuse_a_prosqa_run_group() -> None:
    with pytest.raises(ValueError, match="Stage_B_calibration_01"):
        calibration_args(run_group="Zhu_Run_01")


def test_stage_b_diagnosis_cells_run_and_report_the_t1_diagnosis() -> None:
    run, report = stage_b_cell(13), stage_b_cell(14)
    assert re.search(r'^DIAG_ONLY = ""  #@param', run, re.M) and re.search(r"^DIAG_STEPS = 20000  #@param", run, re.M)
    assert run.rstrip().endswith("!python -m qair.tasks.diagnose run {DIAG_ARGS}")
    assert report.rstrip().endswith("!python -m qair.tasks.diagnose report {DIAG_ARGS}")
    assert '"Stage_B_diag_01"' in stage_b_cell(1)
    namespace: dict = {"RUN_GROUP": "Stage_B_diag_01"}
    exec("\n".join(line for line in run.splitlines() if not line.lstrip().startswith("!")), namespace)  # noqa: S102
    assert namespace["DIAG_ARGS"] == "--steps 20000"


# ------------------------------------------------------------------- Kaggle GPU T4 driver
KAGGLE_NOTEBOOK = REPO_ROOT / "notebooks" / "kaggle_driver.ipynb"


def kaggle_cells() -> list[str]:
    nb = json.loads(KAGGLE_NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def kaggle_cell(prefix: str) -> str:
    (cell,) = [c for c in kaggle_cells() if c.startswith(prefix)]
    return cell


def _exec_stubbed(source: str, overrides: dict) -> dict:
    lines = []
    for line in source.splitlines():
        name = line.split("=")[0].strip()
        if name in overrides and not line.lstrip().startswith(("if ", "for ", "#")):
            line = f"{name} = {overrides[name]!r}"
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
    return namespace


def test_kaggle_driver_is_thin_and_every_module_and_config_exists() -> None:
    source = "\n".join(kaggle_cells())
    assert not re.search(r"^\s*(from|import) qair", source, re.M)
    modules = {m for m in re.findall(r"python -m (qair[\w.]*)", source)}
    expected = {
        "qair.train", "qair.eval", "qair.report", "qair.bench", "qair.config",
        "qair.data.preprocess", "qair.tasks.calibrate", "qair.tasks.diagnose",
    }
    assert expected <= modules
    for module in modules:
        assert importlib.util.find_spec(module) is not None, module
    for path in re.findall(r"(configs/\S+\.yaml)", source):
        if "{" not in path:
            assert (REPO_ROOT / path).exists(), path
    assert "torch.cuda.is_available()" in kaggle_cell("# 2. Setup")
    assert "QAIR_ROOT=/tmp/qair_smoke" in kaggle_cell("# B1. Stage B GPU Smoke")
    assert "QAIR_ROOT=/tmp/qair_smoke" in kaggle_cell("# C1. ProsQA Data Preprocess")


def test_kaggle_prosqa_cell_resolves_every_offered_experiment() -> None:
    cell = kaggle_cell("# C2. ProsQA Run Settings")
    offered = ast.literal_eval(re.search(r"^PROSQA_OFFERED = (\[.*?\])", cell, re.M).group(1))
    assert {"B1_zhu_sym", "Q1_circuit", "A5", "A8", "A1", "A7", "A7c", "Q1_dense"} <= set(offered)
    for exp in offered:
        ns = _exec_stubbed(cell, {"EXPERIMENT": exp, "SEEDS": [0], "RUN_NOW": False, "MAX_MINUTES": 0})
        args = ns["RUN_ARGS"]
        path = REPO_ROOT / args[0]
        assert path.exists(), exp
        assert load_config(path, args[1:]) == load_config(path, ["seed=0"]), exp


def test_kaggle_stage_b_main_cell_resolves_every_offered_experiment() -> None:
    cell = kaggle_cell("# B3. Stage B Main Runs")
    offered = ast.literal_eval(re.search(r"^STAGE_B_EXPERIMENTS = (\[.*?\])", cell, re.M).group(1))
    assert set(offered) == {"Q1_t1", "Q1_t3", "A5_t1", "A5_t3", "A8_t1", "A8_t3"}
    for exp in offered:
        ns = _exec_stubbed(cell, {"STAGE_B_EXP": exp, "STAGE_B_SEEDS": [0], "STAGE_B_SUBSETS": [8000],
                                 "STAGE_B_MAX_MINUTES": 0, "STAGE_B_RUN": False})
        args = ns["STAGE_B_JOBS"][0]
        path = REPO_ROOT / args[0]
        assert path.exists(), exp
        cfg = load_config(path, args[1:])
        assert cfg.exp_id == exp and cfg.data.train_subset == 8000
