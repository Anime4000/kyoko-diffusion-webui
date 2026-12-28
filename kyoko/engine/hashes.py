"""File hashes shown in the PNG text.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/hashes.py (AGPL-3.0).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha256(path, offset=0) -> str:
    result = hashlib.sha256()
    with open(path, "rb") as file:
        file.seek(offset)
        while chunk := file.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def weights_sha256(path: str | Path) -> str:
    """Without the safetensors header, as kohya does. Used for LoRA."""
    with open(path, "rb") as file:
        header = int.from_bytes(file.read(8), "little")
    return _sha256(path, header + 8)


def _read_cache(cache) -> dict:
    try:
        return json.loads(Path(cache).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def cached_sha256(path: str | Path, cache: str | Path) -> str | None:
    """The hash if it is known and the file did not change."""
    path = Path(path).resolve()
    entry, stat = _read_cache(cache).get(str(path)), path.stat()
    if entry and entry["size"] == stat.st_size and entry["mtime"] == stat.st_mtime:
        return entry["sha256"]
    return None


def file_sha256(path: str | Path, cache: str | Path | None = None) -> str:
    """cache: JSON file that keeps the hashes of large files between runs."""
    if cache is None:
        return _sha256(path)
    cache, path = Path(cache), Path(path).resolve()
    if found := cached_sha256(path, cache):
        return found
    stat, result = path.stat(), _sha256(path)
    known = _read_cache(cache)
    known[str(path)] = {"size": stat.st_size, "mtime": stat.st_mtime, "sha256": result}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(known, indent=2), encoding="utf-8")
    return result
