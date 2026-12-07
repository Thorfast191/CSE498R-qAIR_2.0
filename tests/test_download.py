"""Tests for the raw-data downloader, run offline against local file:// URLs."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qair.config import DataConfig
from qair.data import download as dl
from qair.utils.hashing import sha256_file


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """A fake 'remote' folder holding three tiny valid JSON splits."""
    src = tmp_path / "remote"
    src.mkdir()
    for split in dl.SPLITS:
        (src / f"prosqa_{split}.json").write_text(json.dumps([{"split": split}]), encoding="utf-8")
    return src


def make_cfg(source: Path, sha256: dict[str, str] | None = None) -> DataConfig:
    return DataConfig(
        name="prosqa",
        source_repo="local/test",
        source_commit="deadbeef",
        url_template=source.as_uri() + "/prosqa_{split}.json",
        sha256=sha256 or {},
    )


def test_download_copies_files_and_writes_manifest(source: Path, tmp_path: Path) -> None:
    out = tmp_path / "raw" / "prosqa"
    hashes = dl.download(make_cfg(source), out)
    for split in dl.SPLITS:
        local = dl.raw_file(out, "prosqa", split)
        assert local.read_bytes() == (source / f"prosqa_{split}.json").read_bytes()
        assert hashes[split] == sha256_file(local)
    manifest = json.loads((out / dl.MANIFEST).read_text())
    assert manifest["commit"] == "deadbeef"
    assert {s: manifest["files"][s]["sha256"] for s in dl.SPLITS} == hashes
    assert not list(out.glob("*.tmp"))


def test_rerun_with_pinned_hashes_does_not_download(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "raw"
    hashes = dl.download(make_cfg(source), out)

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("files already match; nothing should be fetched")

    monkeypatch.setattr(dl, "fetch", fail)
    assert dl.download(make_cfg(source, sha256=hashes), out) == hashes


def test_pinned_hash_mismatch_raises(source: Path, tmp_path: Path) -> None:
    wrong = {split: "0" * 64 for split in dl.SPLITS}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        dl.download(make_cfg(source, sha256=wrong), tmp_path / "raw")


def test_changed_commit_triggers_redownload(source: Path, tmp_path: Path) -> None:
    out = tmp_path / "raw"
    dl.download(make_cfg(source), out)
    (source / "prosqa_train.json").write_text(json.dumps([{"new": True}]), encoding="utf-8")
    cfg = make_cfg(source)
    cfg.source_commit = "cafebabe"
    dl.download(cfg, out)
    assert json.loads(dl.raw_file(out, "prosqa", "train").read_text()) == [{"new": True}]


def test_invalid_json_is_rejected_and_leaves_nothing(source: Path, tmp_path: Path) -> None:
    (source / "prosqa_valid.json").write_text("<html>404</html>", encoding="utf-8")
    out = tmp_path / "raw"
    with pytest.raises(json.JSONDecodeError):
        dl.download(make_cfg(source), out)
    assert not dl.raw_file(out, "prosqa", "valid").exists()
    assert not list(out.glob("*.tmp"))
