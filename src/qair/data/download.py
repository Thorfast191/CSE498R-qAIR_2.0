"""Download the raw ProsQA splits released with Coconut (Hao et al., 2024).

Usage:
    python -m qair.data.download [CONFIG.yaml] [key.sub=value ...]
    (with no YAML file, `configs/data/prosqa.yaml` is used)

Files are fetched from a pinned commit of facebookresearch/coconut (MIT licence), so the
data cannot change under us. Each file is checked against the SHA-256 recorded in the
config. Files land in `<root>/raw/<name>/` next to a `manifest.json` saying where they came
from. Re-running is a no-op when the files on disk already match.

The raw files are only ever parsed as JSON; nothing in them is executed.
"""
from __future__ import annotations

import json
import os
import shutil
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from qair.config import DataConfig, cli_config
from qair.paths import REPO_ROOT, resolve_paths
from qair.utils.hashing import sha256_file

SPLITS = ("train", "valid", "test")
MANIFEST = "manifest.json"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data" / "prosqa.yaml"


def raw_file(out_dir: Path, name: str, split: str) -> Path:
    """Local path of one raw split, e.g. `raw/prosqa/prosqa_train.json`."""
    return out_dir / f"{name}_{split}.json"


def split_url(cfg: DataConfig, split: str) -> str:
    """Source URL of one split, from the config's template, repo and pinned commit."""
    if not cfg.url_template or not cfg.source_commit:
        raise ValueError("data.url_template and data.source_commit must be set "
                         f"(see {DEFAULT_CONFIG.relative_to(REPO_ROOT)})")
    return cfg.url_template.format(repo=cfg.source_repo, commit=cfg.source_commit, split=split)


def fetch(url: str, dest: Path, timeout: float = 60.0) -> None:
    """Download `url` to `dest` atomically, refusing anything that is not valid JSON.

    The bytes go to a temp file, are parsed once (an HTML error page or a truncated
    download fails here), and only then replace `dest` via `os.replace`.
    """
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, open(tmp, "wb") as f:
            shutil.copyfileobj(response, f)
        with open(tmp, encoding="utf-8") as f:
            json.load(f)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _manifest_commit(out_dir: Path) -> str | None:
    path = out_dir / MANIFEST
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("commit")


def download(cfg: DataConfig, out_dir: Path, force: bool = False) -> dict[str, str]:
    """Make sure every split is in `out_dir` and matches its pinned hash.

    A split is (re)downloaded when it is missing, when `force` is set, when its hash differs
    from the pinned one, or when the files on disk came from a different commit.

    Returns:
        {split: sha256} of the files now on disk.

    Raises:
        ValueError: if a freshly downloaded file does not match its pinned SHA-256.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    same_commit = _manifest_commit(out_dir) == cfg.source_commit
    hashes: dict[str, str] = {}
    changed = False
    for split in SPLITS:
        dest = raw_file(out_dir, cfg.name, split)
        expected = cfg.sha256.get(split)
        stale = (not dest.exists() or not same_commit or force
                 or (expected is not None and sha256_file(dest) != expected))
        if stale:
            fetch(split_url(cfg, split), dest)
            changed = True
        digest = sha256_file(dest)
        if expected is not None and digest != expected:
            raise ValueError(f"SHA-256 mismatch for {dest.name}: config pins {expected}, "
                             f"downloaded file has {digest}. The source changed; do not "
                             "update the pin without checking what changed.")
        hashes[split] = digest

    if changed or not (out_dir / MANIFEST).exists():
        manifest = {
            "dataset": cfg.name,
            "repo": cfg.source_repo,
            "commit": cfg.source_commit,
            "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "files": {
                split: {
                    "file": raw_file(out_dir, cfg.name, split).name,
                    "url": split_url(cfg, split),
                    "sha256": hashes[split],
                    "bytes": raw_file(out_dir, cfg.name, split).stat().st_size,
                }
                for split in SPLITS
            },
        }
        tmp = out_dir / (MANIFEST + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_dir / MANIFEST)
    return hashes


def main(argv: list[str] | None = None) -> None:
    """Download the raw splits into <root>/raw/<name>/ and verify their hashes."""
    cfg = cli_config(argv, description=main.__doc__, default_file=DEFAULT_CONFIG)
    out_dir = resolve_paths(cfg.paths).raw / cfg.data.name
    hashes = download(cfg.data, out_dir)
    for split, digest in hashes.items():
        path = raw_file(out_dir, cfg.data.name, split)
        print(f"{path}  {path.stat().st_size:>11,d} bytes  sha256={digest}")
    unpinned = [s for s in SPLITS if s not in cfg.data.sha256]
    if unpinned:
        print("\nNo SHA-256 pinned yet for", ", ".join(unpinned), "- add this to the data config:")
        print("  sha256:\n" + "\n".join(f"    {s}: {hashes[s]}" for s in SPLITS))
    else:
        print("All files match the pinned SHA-256 hashes.")


if __name__ == "__main__":
    main()
