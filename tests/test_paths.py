"""Tests for path resolution (config > env > default) and staging to scratch."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from qair.config import PathsConfig
from qair.paths import REPO_ROOT, SUBDIRS, resolve_paths, stage_file


def test_config_root_beats_env(tmp_path: Path) -> None:
    paths = resolve_paths(PathsConfig(root=str(tmp_path / "cfg")), env={"QAIR_ROOT": str(tmp_path / "env")})
    assert paths.root == (tmp_path / "cfg").resolve()


def test_env_beats_default(tmp_path: Path) -> None:
    paths = resolve_paths(PathsConfig(), env={"QAIR_ROOT": str(tmp_path / "env")})
    assert paths.root == (tmp_path / "env").resolve()


def test_default_is_repo_workspace() -> None:
    paths = resolve_paths(PathsConfig(), env={}, create=False)
    assert paths.root == (REPO_ROOT / "workspace").resolve()
    assert paths.scratch is None


def test_create_makes_all_subdirs(tmp_path: Path) -> None:
    paths = resolve_paths(PathsConfig(root=str(tmp_path / "r"), scratch=str(tmp_path / "s")), env={})
    for name in SUBDIRS:
        assert getattr(paths, name).is_dir()
        assert getattr(paths, name).parent == paths.root
    assert paths.scratch is not None and paths.scratch.is_dir()
    assert paths.run_dir("Q1_s0") == paths.checkpoints / "Q1_s0"


def test_create_false_touches_nothing(tmp_path: Path) -> None:
    resolve_paths(PathsConfig(root=str(tmp_path / "r")), env={}, create=False)
    assert not (tmp_path / "r").exists()


def test_stage_file_without_scratch_returns_source(tmp_path: Path) -> None:
    src = tmp_path / "x.pt"
    src.write_bytes(b"data")
    paths = resolve_paths(PathsConfig(root=str(tmp_path / "r")), env={})
    assert stage_file(src, paths) == src


def test_stage_file_copies_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "prosqa_abc.pt"
    src.write_bytes(b"0123456789")
    paths = resolve_paths(PathsConfig(root=str(tmp_path / "r")), env={"QAIR_SCRATCH": str(tmp_path / "s")})
    staged = stage_file(src, paths)
    assert staged.parent == paths.scratch and staged.read_bytes() == src.read_bytes()
    assert not list(paths.scratch.glob("*.tmp"))

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("second call must reuse the existing copy")

    monkeypatch.setattr(shutil, "copyfile", fail)
    assert stage_file(src, paths) == staged
