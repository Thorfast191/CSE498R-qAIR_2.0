"""Resolve where data and artefacts live, locally or on Colab/Drive (CLAUDE.md section 3).

Root directory, in order of precedence:
1. `paths.root` in the config (e.g. the CLI override `paths.root=/some/dir`);
2. the environment variable `QAIR_ROOT` (the Colab notebook sets it to the Drive folder);
3. `<repo>/workspace`, which is gitignored, for local CPU work.

Under the root: raw/, processed/, checkpoints/, results/, hf_cache/.

The optional scratch directory (`paths.scratch`, then `QAIR_SCRATCH`) is fast local disk.
On Colab, reading from Drive is slow, so processed files are copied there first
(`stage_file`). No path is hard-coded anywhere else in the package.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Mapping

from qair.config import PathsConfig

# src/qair/paths.py -> repo root (the package is installed in editable mode, `pip install -e .`)
REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT_ENV = "QAIR_ROOT"
SCRATCH_ENV = "QAIR_SCRATCH"
SUBDIRS = ("raw", "processed", "checkpoints", "results", "hf_cache")


@dataclass(frozen=True)
class Paths:
    """Absolute directories for one run. `scratch` is None when no fast local copy is used."""

    root: Path
    raw: Path
    processed: Path
    checkpoints: Path
    results: Path
    hf_cache: Path
    scratch: Path | None = None

    def run_dir(self, run_name: str) -> Path:
        """Checkpoint folder of a run: `checkpoints/<run_name>/`."""
        return self.checkpoints / run_name

    def amplitudes_dir(self, run_name: str) -> Path:
        """Amplitude & interference dump folder of a run: `amplitudes/<run_name>/`."""
        return self.root / "amplitudes" / run_name

    def as_dict(self) -> dict[str, str | None]:
        """Paths as strings, for printing and logging."""
        return {f.name: (None if (v := getattr(self, f.name)) is None else str(v)) for f in fields(self)}


def resolve_paths(
    cfg: PathsConfig | None = None,
    env: Mapping[str, str] | None = None,
    create: bool = True,
) -> Paths:
    """Resolve all directories from the config, then env vars, then the local default.

    Args:
        cfg: the `paths` section of the config (None = all defaults).
        env: environment mapping; defaults to `os.environ` (tests pass a dict).
        create: create the directories if they do not exist yet.
    """
    env = os.environ if env is None else env
    cfg = cfg or PathsConfig()
    root = Path(cfg.root or env.get(ROOT_ENV) or REPO_ROOT / "workspace").expanduser().resolve()
    scratch_str = cfg.scratch or env.get(SCRATCH_ENV)
    scratch = Path(scratch_str).expanduser().resolve() if scratch_str else None
    paths = Paths(root=root, **{name: root / name for name in SUBDIRS}, scratch=scratch)
    if create:
        for name in SUBDIRS:
            getattr(paths, name).mkdir(parents=True, exist_ok=True)
        if scratch is not None:
            scratch.mkdir(parents=True, exist_ok=True)
    return paths


def stage_file(path: str | Path, paths: Paths) -> Path:
    """Copy `path` into the scratch directory (if one is set) and return the path to read.

    Processed files are named by a content hash, so a scratch copy with the same name and
    size is the same file and is reused. The copy goes to a temp file first and is then
    moved into place with `os.replace`, so an interrupted copy never looks complete.
    """
    path = Path(path)
    if paths.scratch is None:
        return path
    dst = paths.scratch / path.name
    if dst.exists() and dst.stat().st_size == path.stat().st_size:
        return dst
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(path, tmp)
    os.replace(tmp, dst)
    return dst
