"""__name__ in a prompt becomes a random line of name.txt.

Behaves like AUTOMATIC1111/stable-diffusion-webui-wildcards scripts/wildcards.py: the seed of an image picks the same lines.
That repository has no license, so this is written anew. Changes: files outside the folder are not read, an empty or
unreadable file is an error instead of a prompt left as it is, and without a folder nothing is replaced.
"""

from __future__ import annotations

import os
import random
import re
from pathlib import Path

from kyoko.config import EngineSettings

WILDCARD = re.compile(r"__[^\s_](?:\S*?[^\s_])?__")


class WildcardError(ValueError):
    pass


def read_lines(folder: Path, name: str) -> list[str] | None:
    """None if there is no such file in the folder."""
    path = os.path.join(folder, f"{name}.txt")
    if not os.path.isfile(path) or not Path(path).resolve().is_relative_to(Path(folder).resolve()):
        return None
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        raise WildcardError(f"Wildcard file {name}.txt is not UTF-8 text") from None
    if not lines:
        raise WildcardError(f"Wildcard file {name}.txt is empty")
    return lines


def replace_wildcards(prompts: list[str], seeds: list[int], folder: Path | None, settings: EngineSettings, warnings: list[str]) -> list[str]:
    """One prompt per image. As in the original every part between two "__" without a space is looked up, also those outside
    a pair, and the "__" are removed even if there is no such file."""
    if folder is None:
        if any(WILDCARD.search(prompt) for prompt in prompts):
            warnings.append("Wildcards are not replaced: there is no wildcards folder")
        return list(prompts)
    result = []
    for i, prompt in enumerate(prompts):
        generator, parts = random.Random(seeds[0 if settings.wildcards_same_seed else i]), prompt.split("__")
        for n, part in enumerate(parts):
            if not part or " " in part:
                continue
            lines = read_lines(folder, part)
            if lines is not None:
                parts[n] = generator.choice(lines)
            elif n % 2 and n < len(parts) - 1:
                warnings.append(f"Wildcard file not found: {part}.txt")
        result.append("".join(parts))
    return result
