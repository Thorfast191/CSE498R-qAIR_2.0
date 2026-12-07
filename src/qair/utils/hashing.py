"""Content hashes used to name caches and identify configs and raw files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks so large files are fine."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(obj: Any) -> str:
    """Serialise `obj` deterministically: sorted keys, no whitespace, no NaN.

    Two dicts with the same content always give the same string, whatever their key order.
    Non-JSON types (e.g. Path) raise, so nothing is hashed by accident via `str()`.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha1_json(obj: Any) -> str:
    """SHA-1 hex digest of `canonical_json(obj)` (used for short cache/config identifiers)."""
    return hashlib.sha1(canonical_json(obj).encode("utf-8")).hexdigest()
