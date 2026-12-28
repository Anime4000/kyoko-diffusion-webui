"""Resizing images, with an upscaler model if one is chosen.

Ported from:
- AUTOMATIC1111/stable-diffusion-webui modules/images.py, upscaler.py, upscaler_utils.py, esrgan_model.py,
  realesrgan_model.py (AGPL-3.0)
- chaiNNer-org/spandrel architectures/ESRGAN, architectures/__arch_helpers (MIT)

Only the ESRGAN network (RRDBNet), which most 4x models use.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from kyoko.config import EngineSettings

log = logging.getLogger("kyoko")
LANCZOS, NEAREST = Image.Resampling.LANCZOS, Image.Resampling.NEAREST
LATENT_MODES = {
    "Latent": {"mode": "bilinear", "antialias": False},
    "Latent (antialiased)": {"mode": "bilinear", "antialias": True},
    "Latent (bicubic)": {"mode": "bicubic", "antialias": False},
    "Latent (bicubic antialiased)": {"mode": "bicubic", "antialias": True},
    "Latent (nearest)": {"mode": "nearest", "antialias": False},
    "Latent (nearest-exact)": {"mode": "nearest-exact", "antialias": False},
}


class UpscaleError(RuntimeError):
    pass


# --- network --------------------------------------------------------------------------------------

def _conv(channels_in, channels_out, kernel=3, bias=True):
    return nn.Conv2d(channels_in, channels_out, kernel, padding=kernel // 2, bias=bias)


def _act():
    return nn.LeakyReLU(0.2, inplace=True)


class DenseBlock(nn.Module):
    def __init__(self, nf, gc=32, plus=False):
        super().__init__()
        self.conv1x1 = _conv(nf, gc, 1, bias=False) if plus else None
        for i in range(4):
            self.add_module(f"conv{i + 1}", nn.Sequential(_conv(nf + i * gc, gc), _act()))
        self.conv5 = nn.Sequential(_conv(nf + 4 * gc, nf))

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(torch.cat((x, x1), 1))
        if self.conv1x1:
            x2 = x2 + self.conv1x1(x)
        x3 = self.conv3(torch.cat((x, x1, x2), 1))
        x4 = self.conv4(torch.cat((x, x1, x2, x3), 1))
        if self.conv1x1:
            x4 = x4 + x2
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf, plus=False):
        super().__init__()
        self.RDB1, self.RDB2, self.RDB3 = (DenseBlock(nf, plus=plus) for _ in range(3))

    def forward(self, x):
        return self.RDB3(self.RDB2(self.RDB1(x))) * 0.2 + x


class Shortcut(nn.Module):
    def __init__(self, sub):
        super().__init__()
        self.sub = sub

    def forward(self, x):
        return x + self.sub(x)


class RRDBNet(nn.Module):
    """scale: of the layers. With a shuffle factor the image grows by scale / shuffle_factor."""

    def __init__(self, in_nc=3, out_nc=3, num_filters=64, num_blocks=23, scale=4, plus=False, shuffle_factor=None):
        super().__init__()
        self.scale, self.shuffle_factor = scale, shuffle_factor
        nf = num_filters
        up = []
        for _ in range(int(math.log(scale, 2))):
            up += [nn.Upsample(scale_factor=2, mode="nearest"), _conv(nf, nf), _act()]
        self.model = nn.Sequential(
            _conv(in_nc, nf), Shortcut(nn.Sequential(*[RRDB(nf, plus) for _ in range(num_blocks)], _conv(nf, nf))),
            *up, _conv(nf, nf), _act(), _conv(nf, out_nc))

    def forward(self, x):
        factor = self.shuffle_factor
        if not factor:
            return self.model(x)
        h, w = x.shape[2:]
        pad_h, pad_w = (factor - h % factor) % factor, (factor - w % factor) % factor
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), "reflect")
        x = self.model(torch.pixel_unshuffle(x, downscale_factor=factor))
        # spandrel cuts at h * scale. The scale of the layers is meant, so the padding stays in.
        return x[:, :, :h * self.scale, :w * self.scale]


def _length(state, prefix) -> int:
    """Highest index after the prefix, plus one."""
    return max((int(m[1]) for key in state if (m := re.match(re.escape(prefix) + r"\.(\d+)\.", key))), default=-1) + 1


def _old_names(state: dict) -> dict:
    """The newer files name the layers differently."""
    if "conv_first.weight" not in state:
        return state
    blocks = [int(m[1]) for key in state if (m := re.match(r"(?:RRDB_trunk|body)\.(\d+)\.", key))]
    ups = [int(m[1]) for key in state if (m := re.match(r"(?:upconv|conv_up)(\d)\.", key))]
    last = max(ups, default=0) * 3
    result = {}
    for key, value in state.items():
        name, kind = key.rsplit(".", 1)
        if name == "conv_first":
            new = "model.0"
        elif name in ("trunk_conv", "conv_body"):
            new = f"model.1.sub.{max(blocks) + 1}"
        elif m := re.fullmatch(r"(?:RRDB_trunk|body)\.(\d+)\.(?:RDB|rdb)(\d)\.conv(\d+)", name):
            new = f"model.1.sub.{m[1]}.RDB{m[2]}.conv{m[3]}.0"
        elif m := re.fullmatch(r"(?:upconv|conv_up)(\d)", name):
            new = f"model.{int(m[1]) * 3}"
        elif name in ("HRconv", "conv_hr"):
            new = f"model.{last + 2}"
        elif name == "conv_last":
            new = f"model.{last + 4}"
        else:
            continue
        result[f"{new}.{kind}"] = value
    return result


def load_network(path: str | Path) -> RRDBNet:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise UpscaleError(f"{Path(path).name} cannot be read: {error}") from error
    for name in ("params_ema", "params-ema", "params", "state_dict", "model"):
        if isinstance(state, dict) and isinstance(state.get(name), dict):
            state = state[name]
            break
    state = _old_names(state) if isinstance(state, dict) else {}
    if "model.0.weight" not in state or not any(key.startswith("model.1.sub.0.RDB1.") for key in state):
        raise UpscaleError(f"{Path(path).name} is not an ESRGAN model. Other upscaler models are not supported.")
    length = _length(state, "model")
    nf, in_nc = state["model.0.weight"].shape[:2]
    out_nc = state[f"model.{length - 1}.weight"].shape[0]
    shuffle = int(math.sqrt(in_nc / out_nc)) if in_nc in (out_nc * 4, out_nc * 16) else None
    with torch.device("meta"):  # no random start values: they would change the global generator
        network = RRDBNet(in_nc, out_nc, nf, _length(state, "model.1.sub") - 1, 2 ** ((length - 5) // 3),
                          any(".conv1x1." in key for key in state), shuffle)
    try:
        network.load_state_dict(state, assign=True)
    except RuntimeError as error:
        raise UpscaleError(f"{Path(path).name} does not fit the ESRGAN network: {error}") from error
    return network.eval().requires_grad_(False)


# --- tiles ----------------------------------------------------------------------------------------

@dataclass
class Grid:
    tiles: list  # [y, height, [[x, width, image], ...]]
    tile_w: int
    tile_h: int
    image_w: int
    image_h: int
    overlap: int


def split_grid(image: Image.Image, tile_w=512, tile_h=512, overlap=64) -> Grid:
    w, h = image.size
    cols = math.ceil((w - overlap) / (tile_w - overlap))
    rows = math.ceil((h - overlap) / (tile_h - overlap))
    dx = (w - tile_w) / (cols - 1) if cols > 1 else 0
    dy = (h - tile_h) / (rows - 1) if rows > 1 else 0

    grid = Grid([], tile_w, tile_h, w, h, overlap)
    for row in range(rows):
        y = int(row * dy)
        if y + tile_h >= h:
            y = h - tile_h
        images = []
        for col in range(cols):
            x = int(col * dx)
            if x + tile_w >= w:
                x = w - tile_w
            images.append([x, tile_w, image.crop((x, y, x + tile_w, y + tile_h))])
        grid.tiles.append([y, tile_h, images])
    return grid


def combine_grid(grid: Grid) -> Image.Image:
    overlap = grid.overlap

    def mask(ramp):
        return Image.fromarray((ramp * 255 / overlap).astype(np.uint8), "L")

    ramp = np.arange(overlap, dtype=np.float32)
    mask_w = mask(ramp.reshape((1, overlap)).repeat(grid.tile_h, axis=0))
    mask_h = mask(ramp.reshape((overlap, 1)).repeat(grid.image_w, axis=1))

    result = Image.new("RGB", (grid.image_w, grid.image_h))
    for y, h, row in grid.tiles:
        combined = Image.new("RGB", (grid.image_w, h))
        for x, w, tile in row:
            if x == 0:
                combined.paste(tile, (0, 0))
                continue
            combined.paste(tile.crop((0, 0, overlap, h)), (x, 0), mask=mask_w)
            combined.paste(tile.crop((overlap, 0, w, h)), (x + overlap, 0))
        if y == 0:
            result.paste(combined, (0, 0))
            continue
        result.paste(combined.crop((0, 0, combined.width, overlap)), (0, y), mask=mask_h)
        result.paste(combined.crop((0, overlap, combined.width, h)), (0, y + overlap))
    return result


@torch.no_grad()
def upscale_patch(network, image: Image.Image) -> Image.Image:
    """The network works on BGR."""
    weight = next(network.parameters())
    x = np.ascontiguousarray(np.transpose(np.array(image.convert("RGB"))[:, :, ::-1], (2, 0, 1))) / 255
    x = network(torch.from_numpy(x).unsqueeze(0).to(device=weight.device, dtype=weight.dtype))[0]
    x = 255.0 * np.moveaxis(x.float().cpu().clamp_(0, 1).numpy(), 0, 2)
    return Image.fromarray(x.round().astype(np.uint8)[:, :, ::-1], "RGB")


def _never() -> bool:
    return False


def upscale_with_network(network, image: Image.Image, tile_size: int, overlap: int, interrupted: Callable = _never) -> Image.Image:
    if tile_size <= 0:
        return upscale_patch(network, image)
    grid = split_grid(image, tile_size, tile_size, overlap)
    tiles, scale = [], 1
    for y, h, row in grid.tiles:
        images = []
        for x, w, tile in row:
            if interrupted():
                return image
            output = upscale_patch(network, tile)
            scale = output.width // tile.width
            images.append([x * scale, w * scale, output])
        tiles.append([y * scale, h * scale, images])
    return combine_grid(Grid(tiles, grid.tile_w * scale, grid.tile_h * scale, grid.image_w * scale, grid.image_h * scale,
                             grid.overlap * scale))


# --- upscalers ------------------------------------------------------------------------------------

BUILT_IN = ("None", "Lanczos", "Nearest")
REAL_ESRGAN = {  # A1111 shows these files under other names and runs them in float16
    "RealESRGAN_x4plus": "R-ESRGAN 4x+", "RealESRGAN_x4plus_anime_6B": "R-ESRGAN 4x+ Anime6B", "RealESRGAN_x2plus": "R-ESRGAN 2x+",
}
OTHER_NETWORKS = ("realesr-general-x4v3", "realesr-general-wdn-x4v3", "realesr-animevideov3")


@dataclass(frozen=True)
class Upscaler:
    name: str
    path: Path | None = None
    scale: int = 4  # as A1111 lists it. The real one is in the file.
    half: bool = False


class UpscalerLibrary:
    """Upscalers by name: the built-in ones, then the .pth and .pt files of the folders."""

    def __init__(self, folders=(), device="cuda"):
        self.folders = [Path(folder) for folder in folders]
        self.device = torch.device(device)
        self.items: dict[str, Upscaler] = {}
        self.loaded: tuple[Upscaler, RRDBNet] | None = None
        self.refresh()

    def refresh(self):
        found = {}
        for folder in self.folders:
            for path in sorted(folder.rglob("*")):
                if path.suffix.lower() not in (".pth", ".pt") or not path.is_file() or path.stem in OTHER_NETWORKS:
                    continue
                name = REAL_ESRGAN.get(path.stem, path.stem)
                found.setdefault(name, Upscaler(name, path, 2 if name.startswith("R-ESRGAN 2x") else 4, name != path.stem))
        built_in = {name: Upscaler(name) for name in BUILT_IN}
        self.items = {**built_in, **{name: found[name] for name in sorted(found, key=str.lower) if name not in built_in}}

    def _network(self, upscaler: Upscaler) -> RRDBNet:
        if self.loaded is None or self.loaded[0] != upscaler:
            network = load_network(upscaler.path)
            half = upscaler.half and self.device.type == "cuda"
            self.loaded = upscaler, network.to(self.device, torch.float16 if half else torch.float32)
        return self.loaded[1]

    def unload(self):
        self.loaded = None

    def upscale(self, name: str, image: Image.Image, scale: float, settings: EngineSettings, interrupted: Callable = _never,
                generator: torch.Generator | None = None) -> Image.Image:
        """The size is rounded down to a multiple of 8. generator: takes the place of the global one of A1111, which builds the
        network again for every image. Its random start values change what the VAE encoder gets afterwards."""
        upscaler = self.items.get(name)
        if upscaler is None:
            raise UpscaleError(f"could not find upscaler named {name}")
        target = int((image.width * scale) // 8 * 8), int((image.height * scale) // 8 * 8)

        for i in range(3):
            if image.width >= target[0] and image.height >= target[1] and (i > 0 or scale != 1):
                break
            if interrupted():
                break
            before = image.size
            if upscaler.path:
                network = self._network(upscaler)
                if generator is not None:
                    torch.rand(sum(x.numel() for x in network.parameters()), generator=generator)
                image = upscale_with_network(network, image, settings.ESRGAN_tile, settings.ESRGAN_tile_overlap, interrupted)
            elif name != "None":
                size = int(image.width * scale), int(image.height * scale)
                image = image.resize(size, resample=LANCZOS if name == "Lanczos" else NEAREST)
            if image.size == before:
                break
        return image if image.size == target else image.resize(target, resample=LANCZOS)


def resize_image(mode: int, image: Image.Image, width: int, height: int, settings: EngineSettings,
                 upscalers: UpscalerLibrary | None = None, upscaler_name: str | None = None, interrupted: Callable = _never,
                 generator: torch.Generator | None = None) -> Image.Image:
    """mode 0: to this size. 1: fill the size, cut the rest. 2: fit into the size, fill the border with the edge colors.
    upscaler_name: else settings.upscaler_for_img2img."""
    name = upscaler_name or settings.upscaler_for_img2img

    def resize(im, w, h):
        if name in (None, "None") or im.mode == "L":
            return im.resize((w, h), resample=LANCZOS)
        scale = max(w / im.width, h / im.height)
        if scale > 1.0:
            if upscalers is None:
                raise UpscaleError(f"could not find upscaler named {name}")
            im = upscalers.upscale(name, im, scale, settings, interrupted, generator)
        return im if im.size == (w, h) else im.resize((w, h), resample=LANCZOS)

    if mode == 0:
        return resize(image, width, height)

    ratio, src_ratio = width / height, image.width / image.height
    if mode == 1:
        src_w = width if ratio > src_ratio else image.width * height // image.height
        src_h = height if ratio <= src_ratio else image.height * width // image.width
    else:
        src_w = width if ratio < src_ratio else image.width * height // image.height
        src_h = height if ratio >= src_ratio else image.height * width // image.width

    resized = resize(image, src_w, src_h)
    result = Image.new("RGB", (width, height))
    result.paste(resized, box=(width // 2 - src_w // 2, height // 2 - src_h // 2))
    if mode == 1:
        return result

    if ratio < src_ratio:
        border = height // 2 - src_h // 2
        if border > 0:
            result.paste(resized.resize((width, border), box=(0, 0, width, 0)), box=(0, 0))
            result.paste(resized.resize((width, border), box=(0, resized.height, width, resized.height)), box=(0, border + src_h))
    elif ratio > src_ratio:
        border = width // 2 - src_w // 2
        if border > 0:
            result.paste(resized.resize((border, height), box=(0, 0, 0, height)), box=(0, 0))
            result.paste(resized.resize((border, height), box=(resized.width, 0, resized.width, height)), box=(border + src_w, 0))
    return result
