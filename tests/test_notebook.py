"""Tests for the unified linear Colab and Kaggle notebook drivers.

Both notebooks must stay thin, self-contained drivers with identical 13-code-cell
top-to-bottom ordering gated by `ACTIVE_SECTION` in Cell 1.
"""
from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

from qair.config import load_config
from qair.paths import REPO_ROOT

COLAB_NB = REPO_ROOT / "notebooks" / "colab_driver.ipynb"
KAGGLE_NB = REPO_ROOT / "notebooks" / "kaggle_driver.ipynb"

EXPECTED_CODE_KEYS = ["1", "2", "3", "A1", "A2", "A3", "B1", "B2", "B3", "B4", "C1", "C2", "C3"]
EXPECTED_MODULES = {
    "qair.train",
    "qair.eval",
    "qair.report",
    "qair.bench",
    "qair.config",
    "qair.data.preprocess",
    "qair.tasks.calibrate",
    "qair.tasks.diagnose",
}
EXPECTED_PROSQA = [
    "B1", "B2", "B1_zhu", "B2_zhu", "B1_zhu_sym", "B2_zhu_sym",
    "Q1_circuit", "A5", "A8", "A1", "A7", "A7c", "Q1_dense",
]


def load_code_cells(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def strip_magics(src: str) -> str:
    return re.sub(r"^(\s*)[!%].*$", r"\1pass", src, flags=re.M)


def cell_key(src: str) -> str:
    first = src.splitlines()[0]
    m = re.match(r"^(?:#@title|#)\s+([ABC][1-4]|[1-3])\.", first)
    assert m, f"Unexpected cell header: {first!r}"
    return m.group(1)


def cell_map(nb_path: Path) -> dict[str, str]:
    cells = load_code_cells(nb_path)
    return {cell_key(c): c for c in cells}


def exec_with_control(nb_path: Path, target_keys: list[str], overrides: dict | None = None) -> tuple[dict, list[tuple[str, str, dict]], str]:
    """Execute Cell 1 + target cells with stubbed `run_step` / save helpers."""
    cmap = cell_map(nb_path)
    calls: list[tuple[str, str, dict]] = []
    saves: list[str] = []

    def fake_run_step(cmd: str, tag: str = "", *, env=None, save: bool = True) -> None:
        calls.append((cmd, tag, {"env": env, "save": save}))

    ns: dict = {
        "QAIR_ROOT": str(REPO_ROOT / "_unused_test_root"),
        "run_step": fake_run_step,
        "save_checkpoint_state": lambda tag="": saves.append(tag),
        "export_archive": lambda tag="", *, force=False: saves.append(f"{tag}:{force}"),
        "rclone_sync": lambda tag="": saves.append(f"rclone:{tag}"),
        "_saves": saves,
    }
    buf = io.StringIO()
    cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)
        with redirect_stdout(buf):
            exec(cmap["1"], ns)  # noqa: S102
            if overrides:
                ns.update(overrides)
            for k in target_keys:
                exec(cmap[k], ns)  # noqa: S102
    finally:
        os.chdir(cwd)
    return ns, calls, buf.getvalue()


def offered_prosqa_colab() -> list[str]:
    line = next(
        line for line in cell_map(COLAB_NB)["1"].splitlines() if line.startswith("EXPERIMENT =")
    )
    return ast.literal_eval(re.search(r"#@param (\[.*?\])", line).group(1))


# ------------------------------------------------------------------ Structure & thin-driver checks
@pytest.mark.parametrize("nb_path", [COLAB_NB, KAGGLE_NB], ids=["colab", "kaggle"])
def test_unified_linear_structure_and_ast(nb_path: Path) -> None:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert [cell_key(c) for c in code_cells] == EXPECTED_CODE_KEYS
    for idx, src in enumerate(code_cells, 1):
        ast.parse(strip_magics(src), filename=f"{nb_path.name}:cell_{idx}")
        assert not re.search(r"^\s*(from|import) qair", src, re.M), f"in-kernel qair import in cell {idx}"
    # No detached Section D export cell in either notebook.
    md_text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert "Section D" not in md_text


@pytest.mark.parametrize("nb_path", [COLAB_NB, KAGGLE_NB], ids=["colab", "kaggle"])
def test_every_called_module_and_config_exists(nb_path: Path) -> None:
    source = "\n".join(load_code_cells(nb_path))
    modules = set(re.findall(r"python -m (qair[\w.]*)", source))
    assert EXPECTED_MODULES <= modules
    for module in modules:
        assert importlib.util.find_spec(module) is not None, module
    for path in re.findall(r"(configs/\S+\.yaml)", source):
        if "{" not in path:
            assert (REPO_ROOT / path).exists(), path


@pytest.mark.parametrize("nb_path", [COLAB_NB, KAGGLE_NB], ids=["colab", "kaggle"])
@pytest.mark.parametrize("active", ["A", "B", "C"])
def test_active_section_skips_inactive_cells_cleanly(nb_path: Path, active: str) -> None:
    inactive = [k for k in EXPECTED_CODE_KEYS if k[0] in ("A", "B", "C") and k[0] != active]
    _, calls, output = exec_with_control(nb_path, inactive, {"ACTIVE_SECTION": active})
    assert calls == []
    for k in inactive:
        assert f"Skipping Cell {k}" in output


# ------------------------------------------------------------------ Colab form UI & persistence
def test_colab_preserves_param_form_and_drive_persistence() -> None:
    c1 = cell_map(COLAB_NB)["1"]
    for name in (
        "ACTIVE_SECTION", "BRANCH", "DRIVE_FOLDER", "RUN_GROUP", "MAX_MINUTES", "STAGE_B_MAX_MINUTES",
        "DIAG_ONLY", "DIAG_STEPS", "CALIBRATION_TASKS", "CALIBRATION_SET",
        "EXPERIMENT", "SEEDS", "TRAIN_SUBSET", "MAX_EPOCHS", "PATIENCE",
        "MODEL_SIZE_N", "N_LAYERS", "N_HEADS", "CIRCUIT_LAYERS", "THINK_STEPS", "EXTRA_OVERRIDES",
    ):
        assert re.search(rf"^{name}\s*=.*#@param", c1, re.M), f"missing #@param on {name}"
    assert set(EXPECTED_PROSQA) <= set(offered_prosqa_colab())

    c2 = cell_map(COLAB_NB)["2"]
    assert "drive.mount(\"/content/drive\")" in c2
    assert 'DRIVE_ROOT = f"/content/drive/MyDrive/{DRIVE_FOLDER}/{RUN_GROUP}"' in c2
    assert 'os.environ["QAIR_ROOT"] = QAIR_ROOT' in c2
    assert "torch.cuda.is_available()" in c2

    c3 = cell_map(COLAB_NB)["3"]
    assert "def save_checkpoint_state(" in c3
    assert "def run_step(" in c3
    assert "finally:" in c3 and "save_checkpoint_state(tag)" in c3


# ------------------------------------------------------------------ Section A (Diagnosis)
@pytest.mark.parametrize("nb_path", [COLAB_NB, KAGGLE_NB], ids=["colab", "kaggle"])
def test_section_a_plans_loops_per_condition_and_reports(nb_path: Path) -> None:
    ns, calls, _ = exec_with_control(
        nb_path, ["A1", "A2", "A3"], {"ACTIVE_SECTION": "A", "RUN_GROUP": "Stage_B_diag_01"}
    )
    assert calls[0][0].startswith("python -m qair.tasks.diagnose plan --steps 20000")
    run_calls = [c for c in calls if "qair.tasks.diagnose run" in c[0]]
    assert len(run_calls) == 9
    for cond, (cmd, tag, _) in zip(ns["ALL_DIAG_CONDITIONS"], run_calls):
        assert f"--only {cond}" in cmd and tag == f"diag_{cond}"
    assert calls[-1][0].startswith("python -m qair.tasks.diagnose report --steps 20000")
    assert any("diag_run_finally" in s for s in ns["_saves"])
    assert any("section_A_final" in s for s in ns["_saves"])

    with pytest.raises(ValueError, match="Stage_B"):
        exec_with_control(nb_path, ["A1"], {"ACTIVE_SECTION": "A", "RUN_GROUP": "Zhu_Run_01"})


# ------------------------------------------------------------------ Section B (Calibration & Main)
@pytest.mark.parametrize("nb_path", [COLAB_NB, KAGGLE_NB], ids=["colab", "kaggle"])
def test_section_b_smoke_bench_calibration_and_main_runs(nb_path: Path) -> None:
    from qair.tasks import calibrate

    ns, calls, _ = exec_with_control(
        nb_path,
        ["B1", "B2", "B3", "B4"],
        {
            "ACTIVE_SECTION": "B",
            "RUN_GROUP": "Stage_B_calibration_01",
            "RUN_B1_SMOKE_BENCH": True,
            "RUN_B2_CALIBRATE": True,
            "RUN_B3_MAIN": True,
            "STAGE_B_EXPERIMENTS": ["Q1_t1", "Q1_t3", "A5_t1", "A5_t3", "A8_t1", "A8_t3"],
            "STAGE_B_SEEDS": [0],
            "STAGE_B_SUBSETS": [8000],
            "STAGE_B_MAX_MINUTES": 0,
        },
    )
    assert calls[0][0] == "python -m qair.train configs/experiments/stage_b/smoke_t3.yaml"
    assert calls[0][2]["env"] == {"QAIR_ROOT": "/tmp/qair_smoke"}
    assert "python -m qair.bench" in calls[1][0]
    for exp in ("A5_t3", "A5_t1", "Q1_t3", "Q1_t1"):
        assert f"configs/experiments/stage_b/{exp}.yaml" in calls[1][0]

    parsed = calibrate.parser().parse_args(["plan", *shlex.split(ns["CALIBRATION_ARGS"])])
    assert len(calibrate.plan(parsed.task, parsed.set)) == 12
    cal_runs = [c for c in calls if "qair.tasks.calibrate run" in c[0]]
    assert len(cal_runs) == 2

    train_jobs = [job for _, _, _, job in ns["STAGE_B_JOBS"]]
    assert len(train_jobs) == 6
    for job in train_jobs:
        cfg = load_config(REPO_ROOT / job[0], job[1:])
        assert cfg.data.train_subset == 8000
    assert any("section_B_final" in s for s in ns["_saves"])

    # Scoped re-calibration and ProsQA RUN_GROUP refusal
    ns2, _, _ = exec_with_control(
        nb_path,
        ["B2"],
        {
            "ACTIVE_SECTION": "B",
            "RUN_GROUP": "Stage_B_calibration_01",
            "CALIBRATION_TASKS": "t3",
            "CALIBRATION_SET": ["data.layout=blocked"],
        },
    )
    p2 = calibrate.parser().parse_args(["plan", *shlex.split(ns2["CALIBRATION_ARGS"])])
    assert all(c.data.layout == "blocked" and c.data.name == "t3" for c in calibrate.plan(p2.task, p2.set))

    with pytest.raises(ValueError, match="Stage_B_calibration_01"):
        exec_with_control(nb_path, ["B2"], {"ACTIVE_SECTION": "B", "RUN_GROUP": "Zhu_Run_01"})


# ------------------------------------------------------------------ Section C (ProsQA)
@pytest.mark.parametrize("nb_path", [COLAB_NB, KAGGLE_NB], ids=["colab", "kaggle"])
@pytest.mark.parametrize("experiment", EXPECTED_PROSQA)
def test_stage_c_blank_fields_reproduce_experiment_yaml(nb_path: Path, experiment: str) -> None:
    ns, calls, _ = exec_with_control(
        nb_path,
        ["C2"],
        {"ACTIVE_SECTION": "C", "EXPERIMENT": experiment, "SEEDS": [0], "MAX_MINUTES": 0, "RUN_C2_TRAIN": False},
    )
    args = ns["RUN_ARGS"]
    path = REPO_ROOT / args[0]
    assert path.exists()
    assert load_config(path, args[1:]) == load_config(path, ["seed=0"])
    assert calls[0][0].startswith("python -m qair.config --brief ")
    assert not any("qair.train" in c[0] for c in calls)


@pytest.mark.parametrize("nb_path", [COLAB_NB, KAGGLE_NB], ids=["colab", "kaggle"])
def test_stage_c_overrides_and_data_bench_eval(nb_path: Path) -> None:
    ns, calls, _ = exec_with_control(
        nb_path,
        ["C1", "C2", "C3"],
        {
            "ACTIVE_SECTION": "C",
            "RUN_C1_DATA_BENCH": True,
            "RUN_C1_SMOKE": True,
            "RUN_C2_TRAIN": True,
            "RUN_C3_EVAL": True,
            "EVAL_SPLIT": "test",
            "EXPERIMENT": "Q1_circuit",
            "SEEDS": [0, 1],
            "TRAIN_SUBSET": "1000",
            "PATIENCE": "off",
            "MAX_EPOCHS": "7",
            "N_LAYERS": "3",
            "N_HEADS": "2",
            "MAX_MINUTES": 30,
            "EXTRA_OVERRIDES": "train.micro_batch_size=32",
        },
    )
    cfg = load_config(REPO_ROOT / ns["RUN_ARGS"][0], ns["RUN_ARGS"][1:])
    assert cfg.exp_id == "Q1_circuit" and cfg.data.train_subset == 1000 and cfg.train.patience == "off"
    assert cfg.train.max_epochs == 7 and (cfg.model.n_layers, cfg.model.n_heads) == (3, 2)
    assert cfg.train.max_minutes == 30 and cfg.train.micro_batch_size == 32

    cmds = [c[0] for c in calls]
    assert "python -m qair.data.preprocess" in cmds[0]
    assert any("smoke_b1.yaml" in c for c in cmds)
    assert any("qair.bench" in c and "B1_zhu_sym.yaml" in c for c in cmds)
    assert sum("qair.train configs/experiments/Q1_circuit.yaml" in c for c in cmds) == 2
    assert sum("qair.report" in c for c in cmds) == 2
    assert sum("qair.eval" in c and "eval.split=test" in c for c in cmds) == 2
    assert any("section_C_final" in s for s in ns["_saves"])


# ------------------------------------------------------------------ Kaggle persistence & rclone
def test_kaggle_export_atomic_freeguard_tmp_exclusion_and_finally(tmp_path: Path, monkeypatch) -> None:
    cmap = cell_map(KAGGLE_NB)
    work = tmp_path / "working"
    tmp_dir = tmp_path / "tmp"
    root = work / "Stage_B_diag_01"
    (root / "results").mkdir(parents=True)
    (root / "checkpoints" / "run_a").mkdir(parents=True)
    work.mkdir(exist_ok=True)
    tmp_dir.mkdir(exist_ok=True)
    (root / "results" / "summary.txt").write_text("ok\n", encoding="utf-8")
    (root / "results" / "partial.tmp").write_text("ignore", encoding="utf-8")
    (root / "checkpoints" / "run_a" / "last.pt").write_bytes(b"x" * 2048)
    (root / "checkpoints" / "run_a" / "writing.pt.tmp").write_bytes(b"y" * 256)

    ns: dict = {
        "QAIR_ROOT": str(root),
        "RUN_GROUP": "Stage_B_diag_01",
        "INCLUDE_CHECKPOINTS": True,
        "AUTO_EXPORT_EACH_RUN": True,
        "CLOUD_BACKUP": "none",
        "RCLONE_REMOTE": "gdrive:qAIR_2.0",
        "SYNC_INTERVAL_SEC": 300,
    }
    exec(cmap["3"], ns)  # noqa: S102
    ns["WORKING_DIR"] = str(work)
    ns["TMP_DIR"] = str(tmp_dir)

    # Normal export creates both archives atomically and excludes *.tmp files.
    ns["export_archive"]("t1")
    res_zip = work / "Stage_B_diag_01_results.zip"
    full_zip = work / "Stage_B_diag_01_full.zip"
    assert res_zip.exists() and full_zip.exists()
    with zipfile.ZipFile(res_zip) as zf:
        assert zf.namelist() == ["results/summary.txt"]
    with zipfile.ZipFile(full_zip) as zf:
        names = set(zf.namelist())
        assert "results/summary.txt" in names and "checkpoints/run_a/last.pt" in names
        assert not any(n.endswith(".tmp") for n in names)

    # Second export replaces the single archive (no duplicate zips).
    (root / "results" / "summary.txt").write_text("updated\n", encoding="utf-8")
    ns["export_archive"]("t2")
    assert sorted(p.name for p in work.glob("*.zip")) == [
        "Stage_B_diag_01_full.zip",
        "Stage_B_diag_01_results.zip",
    ]
    with zipfile.ZipFile(res_zip) as zf:
        assert zf.read("results/summary.txt") == b"updated\n"

    # Low free-space guard skips full checkpoint zip instead of crashing.
    full_zip.unlink()
    real_du = shutil.disk_usage
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda p: SimpleNamespace(total=10000, used=9000, free=1000),
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        ns["export_archive"]("low_disk")
    assert res_zip.exists() and not full_zip.exists()
    assert "skipping full checkpoint zip" in buf.getvalue()
    monkeypatch.setattr(shutil, "disk_usage", real_du)

    # run_step runs export_archive + rclone_sync in finally even when command fails.
    rclone_calls: list[list[str]] = []
    ns["CLOUD_BACKUP"] = "rclone"
    ns["INCLUDE_CHECKPOINTS"] = False
    orig_run = subprocess.run

    def fake_subprocess_run(cmd, *a, **kw):
        if isinstance(cmd, list) and cmd and cmd[0] == "rclone":
            rclone_calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return orig_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)
    with pytest.raises(subprocess.CalledProcessError):
        ns["run_step"]("python -c 'import sys; sys.exit(2)'", tag="fail_case")
    assert any(c[0] == "rclone" and "--exclude=*.tmp" in c for c in rclone_calls)
    assert res_zip.exists()


def test_kaggle_rclone_missing_secret_fails_clearly(tmp_path: Path, monkeypatch) -> None:
    cmap = cell_map(KAGGLE_NB)
    repo = tmp_path / "qAIR_2.0_code"
    (repo / ".git").mkdir(parents=True)
    orig_run = subprocess.run

    def fake_run(cmd, *a, **kw):
        if isinstance(cmd, list) and cmd and cmd[0] == "git":
            return subprocess.CompletedProcess(cmd, 0, stdout="deadbeef mock\n", stderr="")
        if isinstance(cmd, list) and "-m" in cmd and "pip" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return orig_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/rclone" if name == "rclone" else None)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", SimpleNamespace(
        UserSecretsClient=lambda: SimpleNamespace(get_secret=lambda k: "")
    ))

    # Avoid actually chdir-ing into tmp_path/qAIR_2.0_code or touching /kaggle/working.
    c2 = cmap["2"].replace('REPO = "/kaggle/working/qAIR_2.0_code"', f"REPO = {str(repo)!r}")
    c2 = c2.replace('QAIR_ROOT = f"/kaggle/working/{RUN_GROUP}"', f'QAIR_ROOT = f"{tmp_path}/{{RUN_GROUP}}"')
    c2 = c2.replace('QAIR_SCRATCH = "/tmp/qair_scratch"', f'QAIR_SCRATCH = "{tmp_path}/scratch"')

    ns: dict = {
        "BRANCH": "main",
        "REPO_URL": "https://example.invalid/repo.git",
        "COMMIT": "",
        "RUN_GROUP": "Stage_B_diag_01",
        "GPU_ID": 0,
        "RESUME_FROM": "",
        "CLOUD_BACKUP": "rclone",
        "RCLONE_REMOTE": "gdrive:qAIR_2.0",
    }
    cwd = os.getcwd()
    try:
        with pytest.raises(RuntimeError, match="RCLONE_CONF"):
            exec(c2, ns)  # noqa: S102
    finally:
        os.chdir(cwd)
