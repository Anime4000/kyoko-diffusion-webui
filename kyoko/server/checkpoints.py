"""The list of checkpoints and the names they can be selected by.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/sd_models.py (AGPL-3.0). Files that are not SDXL
are left out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open

from kyoko.engine.checkpoint import CheckpointError, check_sdxl
from kyoko.engine.hashes import cached_sha256
from kyoko.engine.lora import natural_sort_key


@dataclass
class CheckpointInfo:
    path: Path
    name: str  # path inside the folder
    sha256: str | None = None

    @property
    def hash(self) -> str | None:
        return self.sha256[:10] if self.sha256 else None

    @property
    def title(self) -> str:
        return f"{self.name} [{self.hash}]" if self.hash else self.name

    @property
    def model_name(self) -> str:
        return Path(self.name.replace("/", "_").replace("\\", "_")).stem

    @property
    def config(self) -> str | None:
        path = self.path.with_suffix(".yaml")
        return str(path) if path.exists() else None

    @property
    def ids(self) -> list[str]:
        ids = [self.model_name, self.title, self.name, self.path.stem]
        if self.hash:
            ids += [self.hash, self.sha256, f"{self.path.stem} [{self.hash}]"]
        return ids


class CheckpointList:
    def __init__(self, folder: str | Path | None, hash_cache: str | Path):
        self.folder = Path(folder).resolve() if folder else None
        self.hash_cache = hash_cache
        self.extra: list[Path] = []
        self.items: list[CheckpointInfo] = []
        self.refresh()

    def add(self, path: str | Path) -> CheckpointInfo:
        """A file outside the folder. Raises CheckpointError if it is not SDXL."""
        path = Path(path).resolve()
        self._check(path)
        if path not in [x.path for x in self.items]:
            self.extra.append(path)
            self.refresh()
        return next(x for x in self.items if x.path == path)

    @staticmethod
    def _check(path):
        with safe_open(path, framework="pt") as file:
            check_sdxl({key: tuple(file.get_slice(key).get_shape()) for key in file.keys()})

    def refresh(self):
        found = []
        if self.folder:
            for path in sorted(self.folder.rglob("*.safetensors"), key=lambda p: natural_sort_key(str(p))):
                if path.name.endswith(".vae.safetensors"):
                    continue
                try:
                    self._check(path)
                except (CheckpointError, OSError):
                    continue
                except Exception:  # SafetensorError has no public base class
                    continue
                found.append(CheckpointInfo(path, str(path.relative_to(self.folder))))
        self.items = [CheckpointInfo(path, path.name) for path in self.extra] + found
        self.update_hashes()

    def update_hashes(self):
        for item in self.items:
            item.sha256 = cached_sha256(item.path, self.hash_cache)

    def title_of(self, path: Path) -> str:
        """Titles get the hash once the file was loaded."""
        return next(x.title for x in self.items if x.path == path)

    def find(self, name: str | None) -> CheckpointInfo | None:
        """Exact name, title or hash."""
        return next((x for x in self.items if name in x.ids), None) if name else None

    def closest(self, name: str | None) -> CheckpointInfo | None:
        if not name:
            return None
        if exact := self.find(name):
            return exact
        for text in (name, re.sub(r"\s*\[[^]]+]\s*$", "", name)):
            if found := sorted((x for x in self.items if text in x.title), key=lambda x: len(x.title)):
                return found[0]
        return None
