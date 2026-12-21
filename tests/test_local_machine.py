"""Tests for Apple Silicon MPS compatibility, amplitude dumping, and local M4 notebooks."""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from qair.analysis.dump_amplitudes import capture_block, dump_run_amplitudes
from qair.config import Config, validate
from qair.models.registry import build_model
from qair.paths import REPO_ROOT, resolve_paths
from qair.train import DEVICE_ENV, Trainer, pick_device, train
from qair.utils.ckpt import capture_rng, load_checkpoint, restore_rng, save_checkpoint

LOCAL_NB_DIR = REPO_ROOT / "notebooks" / "local_machine"
NOTEBOOKS = {
    "Q1_circuit": (LOCAL_NB_DIR / "run_Q1_circuit.ipynb", 32),  # 32: 16 GB M4 (2026-12-22)
    "A5": (LOCAL_NB_DIR / "run_A5.ipynb", 128),
    "A8": (LOCAL_NB_DIR / "run_A8.ipynb", 64),
}


def _tiny_cfg(fake_cfg: Config, root: Path, model_kw: dict, **train_kw) -> Config:
    cfg = copy.deepcopy(fake_cfg)
    cfg.exp_id = "amp_test"
    cfg.paths.root = str(root)
    cfg.model.n_qubits, cfg.model.n_heads, cfg.model.n_layers = 3, 2, 2
    for key, val in model_kw.items():
        setattr(cfg.model, key, val)
    cfg.train.batch_size = 2
    cfg.train.max_epochs = 1
    cfg.train.warmup_steps = 0
    cfg.train.patience = "off"
    cfg.train.log_every = 1
    for key, val in train_kw.items():
        setattr(cfg.train, key, val)
    validate(cfg)
    return cfg


def _load_code_cells(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _extract_resolve_drive_base(nb_path: Path):
    """Compile and return `resolve_drive_base` from Cell 2 without running top-level mount checks."""
    c2 = _load_code_cells(nb_path)[1]
    tree = ast.parse(c2)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "resolve_drive_base")
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict = {"Path": Path, "shutil": __import__("shutil"), "subprocess": __import__("subprocess")}
    exec(compile(mod, str(nb_path), "exec"), ns)  # noqa: S102
    return ns["resolve_drive_base"]


# ------------------------------------------------------------------ MPS device & checkpoint compat
def test_pick_device_env_preferences(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DEVICE_ENV, raising=False)
    assert pick_device().type in ("cuda", "cpu")
    assert pick_device("cpu").type == "cpu"
    assert pick_device("auto").type in ("cuda", "mps", "cpu")
    monkeypatch.setenv(DEVICE_ENV, "cpu")
    assert pick_device().type == "cpu"
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        with pytest.warns(UserWarning, match="MPS is unavailable"):
            assert pick_device("mps").type == "cpu"
    with pytest.raises(ValueError, match="Unknown device preference"):
        pick_device("tpu")


def test_rng_restore_backward_compatible_without_mps_key(tmp_path: Path) -> None:
    torch.manual_seed(7)
    state = capture_rng()
    assert "mps" in state
    state.pop("mps")  # simulate checkpoint saved before MPS support
    save_checkpoint({"rng": state}, tmp_path / "old.pt")
    loaded = load_checkpoint(tmp_path / "old.pt")
    restore_rng(loaded["rng"])  # must not raise


def test_try_resume_handles_empty_scaler_dict(fake_cfg: Config, tmp_path: Path) -> None:
    cfg = _tiny_cfg(fake_cfg, tmp_path, {"name": "softmax_gpt"}, stop_after_steps=1)
    train(cfg, quiet=True)
    ckpt_path = resolve_paths(cfg.paths).run_dir(cfg.run_name) / "last.pt"
    state = load_checkpoint(ckpt_path)
    state["scaler"] = {}  # simulate checkpoint written on MPS/CPU
    save_checkpoint(state, ckpt_path)
    resumed = Trainer(cfg, quiet=True)
    assert resumed.try_resume() is True
    assert resumed.step == 1


# ------------------------------------------------------------------ Amplitude & interference dumper
@pytest.mark.parametrize(
    "model_kw, expected_kind",
    [
        ({"name": "quantum_gpt", "mixing": "coherent"}, "interference"),
        ({"name": "quantum_gpt", "mixing": "incoherent"}, "interference"),
        ({"name": "softmax_gpt", "match_params_to": "quantum_gpt"}, "softmax"),
    ],
    ids=["Q1_circuit", "A8", "A5"],
)
def test_dump_amplitudes_exact_parity_and_schema(fake_cfg: Config, tmp_path: Path, model_kw: dict, expected_kind: str) -> None:
    cfg = _tiny_cfg(fake_cfg, tmp_path, model_kw)
    train(cfg, quiet=True)
    paths = resolve_paths(cfg.paths)
    out_dir = dump_run_amplitudes(cfg, paths, splits=("valid", "test"), ckpt_choice="auto", batch_size=2)
    assert out_dir == paths.amplitudes_dir(cfg.run_name)
    assert (out_dir / "manifest.json").is_file()
    assert not list(out_dir.glob("*.tmp*"))

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["blocks"]) >= {"valid", "test"}

    for blk in ("valid", "test"):
        pt_path = out_dir / f"{blk}.pt"
        npz_path = out_dir / f"{blk}_summary.npz"
        assert pt_path.is_file() and npz_path.is_file()
        data = torch.load(pt_path, map_location="cpu", weights_only=True)
        n, t_max = data["meta"]["n"], data["meta"]["t_max"]
        assert data["logits_ans"].shape == (n, len(data["vocab"]))
        assert data["hidden_final_ans"].dtype == torch.float16
        assert data["tok_embeddings"].shape == (len(data["vocab"]), cfg.model.d_model)
        assert data["rule_wrong_indices"].ndim == 1
        assert len(data["layers"]) == cfg.model.n_layers
        for layer in data["layers"]:
            assert layer["kind"] == expected_kind
            assert layer["hidden_pre_attn_ans"].dtype == torch.float16
            assert layer["hidden_post_attn_ans"].dtype == torch.float16
            assert layer["hidden_post_block_ans"].dtype == torch.float16
            if expected_kind == "interference":
                for k in ("psi", "q", "k", "v", "phi"):
                    assert layer[k].shape == (n, cfg.model.n_heads, cfg.model.d_head)
                    assert layer[k].dtype == torch.complex64
                assert layer["c_ans"].shape == (n, cfg.model.n_heads, t_max)
                assert layer["c_ans"].dtype == torch.complex64
                assert layer["U_q"].dtype == torch.complex64
                assert layer["beta"].shape == (cfg.model.n_heads,)
                assert layer["norm2_ans"].shape == (n, cfg.model.n_heads)
                assert layer["cancellation_ratio_ans"].shape == (n, cfg.model.n_heads)
                assert torch.isfinite(layer["cancellation_ratio_ans"]).all()
            else:
                assert layer["attn_weights_ans"].shape == (n, cfg.model.n_heads, t_max)
                assert layer["attn_weights_ans"].dtype == torch.float16
                assert layer["temperature"].shape == (cfg.model.n_heads,)
        npz = np.load(npz_path)
        assert "rule_wrong_indices" in npz and "two_cand_logp" in npz

    # Verify exact logit parity against standard model(input_ids).
    trainer = Trainer(cfg, paths, quiet=True)
    ckpt = load_checkpoint(paths.run_dir(cfg.run_name) / "best.pt")
    model = build_model(cfg.model, trainer.vocab_size()).eval()
    model.load_state_dict(ckpt["model"])
    payload, _ = capture_block(
        model, trainer.data.valid, torch.device("cpu"),
        block_name="valid", cfg=cfg, ckpt_path=paths.run_dir(cfg.run_name) / "best.pt", ckpt_meta=ckpt, batch_size=2,
    )
    saved_valid = torch.load(out_dir / "valid.pt", map_location="cpu", weights_only=True)
    assert torch.allclose(payload["logits_ans"], saved_valid["logits_ans"], atol=1e-5)
    for i in range(len(trainer.data.valid)):
        item = trainer.data.valid[i]
        ids = item["input_ids"].unsqueeze(0)
        e = trainer.data.valid.encoded[i]
        cp = e.prompt_len + e.answer_concept
        with torch.no_grad():
            ref_logp, _ = model(ids)
        assert torch.allclose(ref_logp[0, cp], payload["logits_ans"][i], atol=1e-5)


# ------------------------------------------------------------------ Local M4 notebooks
@pytest.mark.parametrize("exp_id, spec", list(NOTEBOOKS.items()), ids=list(NOTEBOOKS))
def test_local_notebook_structure_ast_and_defaults(exp_id: str, spec: tuple[Path, int]) -> None:
    nb_path, expected_mbs = spec
    assert nb_path.is_file(), nb_path
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    raw_text = nb_path.read_text(encoding="utf-8")
    assert "/Users/" not in raw_text, f"hardcoded macOS user path in {nb_path.name}"

    code_cells = _load_code_cells(nb_path)
    assert len(code_cells) == 8
    for idx, src in enumerate(code_cells, 1):
        first = src.splitlines()[0]
        assert first.startswith(f"# {idx}."), f"unexpected header in cell {idx}: {first!r}"
        ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")
        assert not re.search(r"^\s*(from|import) qair", src, re.M), f"in-kernel qair import in cell {idx}"

    joined = "\n".join(code_cells)
    assert "PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0" not in joined or "NOT setting" in joined
    assert "os.environ[\"PYTORCH_MPS_HIGH_WATERMARK_RATIO\"]" not in joined

    for module in set(re.findall(r"python -m (qair[\w.]*)", joined)):
        assert importlib.util.find_spec(module) is not None, module
    for cfg_file in set(re.findall(r"(configs/\S+\.yaml)", joined)):
        assert (REPO_ROOT / cfg_file).is_file(), cfg_file

    ns: dict = {}
    exec(code_cells[0], ns)  # noqa: S102
    assert ns["EXP_ID"] == exp_id
    assert ns["MODEL_CONFIG"] == f"configs/experiments/{exp_id}.yaml"
    assert ns["MICRO_BATCH_SIZE"] == expected_mbs
    assert ns["SEEDS"] == [0, 1, 2]
    assert ns["DEVICE_PREF"] == "mps"
    assert ns["STOP_AFTER_STEPS"] == 2900
    assert ns["MAX_MINUTES"] == 90


@pytest.mark.parametrize("exp_id, spec", list(NOTEBOOKS.items()), ids=list(NOTEBOOKS))
def test_local_notebook_drive_resolution(exp_id: str, spec: tuple[Path, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nb_path, _ = spec
    fn = _extract_resolve_drive_base(nb_path)
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    # No Drive mount and no rclone fallback -> fail fast.
    with pytest.raises(RuntimeError, match="Google Drive mount not found"):
        fn(override="", use_rclone=False)

    # Manual override resolves cleanly.
    manual = tmp_path / "custom_drive"
    manual.mkdir()
    base, mode = fn(override=str(manual), use_rclone=False)
    assert base == manual.resolve() and mode == "override"

    # Auto-detect single Google Drive for Desktop mount.
    gd = fake_home / "Library" / "CloudStorage" / "GoogleDrive-test@example.com" / "My Drive"
    gd.mkdir(parents=True)
    base, mode = fn(override="", use_rclone=False)
    assert base == gd and mode == "gdrive_desktop"
