"""File hashes shown in the PNG text.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/hashes.py (AGPL-3.0).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha256(path, offset=0) -> str:
    with open(path, "rb") as file:
        file.seek(offset)
        return hashlib.file_digest(file, "sha256").hexdigest()


def weights_sha256(path: str | Path) -> str:
    """Without the safetensors header, as kohya does. Used for LoRA."""
    with open(path, "rb") as file:
        header = int.from_bytes(file.read(8), "little")
    return _sha256(path, header + 8)


def file_sha256(path: str | Path, cache: str | Path | None = None) -> str:
    """cache: JSON file that keeps the hashes of large files between runs."""
    if cache is None:
        return _sha256(path)
    cache, path = Path(cache), Path(path).resolve()
    stat = path.stat()
    try:
        known = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}
    entry = known.get(str(path))
    if not entry or entry["size"] != stat.st_size or entry["mtime"] != stat.st_mtime:
        entry = {"size": stat.st_size, "mtime": stat.st_mtime, "sha256": _sha256(path)}
        known[str(path)] = entry
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known, indent=2), encoding="utf-8")
    return entry["sha256"]
