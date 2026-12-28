"""Which model family a file belongs to, read from the names and shapes of its weights. For the badges on the page.

File names and metadata are often missing or wrong. The input size of the cross attention is not: it is the width of the text encoders.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from safetensors import safe_open

Shapes = dict[str, tuple[int, ...]]

BY_CONTEXT = {768: "SD1.5", 1024: "SD2", 1280: "SDXL refiner", 2048: "SDXL"}
USABLE = ("SDXL", "Unknown")  # Unknown: worth a try
CROSS_ATTENTION = re.compile(r"(.*attn2[._]to_k)\.(.+)")
DOWN = ("lora_down.weight", "lora_A.weight", "lora.down.weight", "hada_w1_b", "hada_w2_b", "diff", "weight")


def read_shapes(path: str | Path) -> Shapes:
    with safe_open(path, framework="pt") as file:
        return {key: tuple(file.get_slice(key).get_shape()) for key in file.keys()}


def context_width(shapes: Shapes) -> int | None:
    """The input size of the first cross attention that says it."""
    layers: dict[str, Shapes] = {}
    for key, shape in shapes.items():
        if len(shape) >= 2 and (match := CROSS_ATTENTION.fullmatch(key)):
            layers.setdefault(match[1], {})[match[2]] = shape
    for layer in layers.values():
        found = [layer[name][1] for name in DOWN if name in layer]
        w1, w2 = (layer.get(f"{name}_b") or layer.get(name) for name in ("lokr_w1", "lokr_w2"))
        if w1 and w2:
            found.append(w1[1] * w2[1])
        for width in found:
            if width in BY_CONTEXT:
                return width
    return None


def other_family(shapes: Shapes) -> str | None:
    names = "\n".join(shapes)
    if re.search(r"double_blocks[._]|single_transformer_blocks[._]", names):
        return "Flux"
    if re.search(r"joint_blocks[._]", names):
        return "SD3"
    if re.search(r"^(lora_unet_|net\.|diffusion_model\.|transformer\.|model\.diffusion_model\.)?blocks[._]\d+[._]cross_attn[._]", names, re.M):
        return "Anima"
    return None


def lora_kind(shapes: Shapes, metadata: dict[str, str]) -> str:
    if width := context_width(shapes):
        return BY_CONTEXT[width]
    if family := other_family(shapes):
        return family
    if any(key.startswith(("lora_te2_", "text_encoder_2.")) for key in shapes):
        return "SDXL"
    base = metadata.get("ss_base_model_version", "")
    if base.startswith("sdxl_"):
        return "SDXL"
    if base.startswith("sd_v2") or metadata.get("ss_v2") == "True":
        return "SD2"
    return "SD1.5" if base.startswith("sd_v1") else "Unknown"


def checkpoint_kind(shapes: Shapes) -> str:
    return BY_CONTEXT.get(context_width(shapes)) or other_family(shapes) or ("SD3" if any("x_embedder.proj." in key for key in shapes) else "Unknown")


@lru_cache(maxsize=4096)
def _file_kind(path: str, modified: int, metadata: tuple) -> str:
    try:
        return lora_kind(read_shapes(path), dict(metadata))
    except Exception:  # SafetensorError has no public base class
        return "Unknown"


def lora_file_kind(path: Path, metadata: dict[str, str]) -> str:
    """Remembers the answer until the file changes."""
    keys = ("ss_base_model_version", "ss_v2")
    return _file_kind(str(path), path.stat().st_mtime_ns, tuple((k, str(metadata[k])) for k in keys if k in metadata))
