"""Ultimate SD upscale: enlarges an image, then redraws it tile by tile with img2img.

Ported from Coyote-A/ultimate-upscale-for-automatic1111 scripts/ultimate-upscale.py (GPL-3.0).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable, Iterator

from PIL import Image, ImageDraw, ImageOps

from kyoko.config import EngineSettings, GenerationConfig, UltimateConfig
from kyoko.engine.upscale import UpscalerLibrary

LANCZOS, BICUBIC = Image.Resampling.LANCZOS, Image.Resampling.BICUBIC
LINEAR, CHESS, NO_REDRAW = range(3)
NO_FIX, BAND_PASS, HALF_TILE, INTERSECTIONS = range(4)


def target_size(config: GenerationConfig, image: Image.Image) -> tuple[int, int]:
    u = config.ultimate
    if u.target_size_type == 1:
        return u.custom_width, u.custom_height
    if u.target_size_type == 2:
        return tuple(math.ceil(x * u.custom_scale / 64) * 64 for x in image.size)
    return config.width, config.height


def tile_size(u: UltimateConfig) -> tuple[int, int]:
    return u.tile_width or u.tile_height, u.tile_height or u.tile_width


def grid(u: UltimateConfig, size: tuple[int, int]) -> tuple[int, int]:
    """(columns, rows)"""
    return tuple(math.ceil(x / tile) for x, tile in zip(size, tile_size(u)))


def count_tiles(u: UltimateConfig, size: tuple[int, int]) -> int:
    cols, rows = grid(u, size)
    count = rows * cols if u.redraw_mode != NO_REDRAW else 0
    if u.seams_fix_type == BAND_PASS:
        count += rows + cols - 2
    elif u.seams_fix_type in (HALF_TILE, INTERSECTIONS):
        count += rows * (cols - 1) + (rows - 1) * cols
        if u.seams_fix_type == INTERSECTIONS:
            count += (rows - 1) * (cols - 1)
    return count


# --- enlarge --------------------------------------------------------------------------------------

def scale_factors(scale: int) -> list[int]:
    """The steps to a whole number: 8 is 4 and 2. The result can be larger than `scale`."""
    def factor(number):
        return 2 if number == 1 else next((x for x in (4, 3, 2) if number % x == 0), 0)

    while factor(scale) == 0:
        scale += 1
    result, current = [], 1
    while current < scale:
        step = factor(scale // current)
        if step == 0:  # 10 is 2 and 5. The original fails here
            break
        result.append(step)
        current *= step
    return result


def enlarge(image: Image.Image, size: tuple[int, int], name: str, settings: EngineSettings, upscalers: UpscalerLibrary,
            interrupted: Callable) -> Image.Image:
    if name != "None":
        for scale in scale_factors(math.ceil(max(size) / max(image.size))):
            image = upscalers.upscale(name, image, scale, settings, interrupted)
    return image.resize(size, resample=LANCZOS)


# --- tiles ----------------------------------------------------------------------------------------

# Each part gives (mask, width, height, padding) for one tile after another.
Tiles = Iterator[tuple[Image.Image, int, int, int]]


def redraw_tiles(u: UltimateConfig, size: tuple[int, int]) -> Tiles:
    (tile_w, tile_h), (cols, rows) = tile_size(u), grid(u, size)
    width, height = (math.ceil((x + u.padding) / 64) * 64 for x in (tile_w, tile_h))
    places = [(x, y) for y in range(rows) for x in range(cols)]
    if u.redraw_mode == CHESS:
        places.sort(key=lambda place: (place[0] + place[1]) % 2)  # keeps the order within a color
    for x, y in places:
        mask = Image.new("L", size, "black")
        # one pixel over the edge, as in the original
        ImageDraw.Draw(mask).rectangle((x * tile_w, y * tile_h, (x + 1) * tile_w, (y + 1) * tile_h), fill="white")
        yield mask, width, height, u.padding


def _bar(width: int, height: int, angle: int) -> Image.Image:
    """Bright in the middle, black at two edges. angle 0: top and bottom, 90: left and right."""
    gradient, result = Image.linear_gradient("L"), Image.new("L", (width, height), "black")
    half = (width, height // 2) if angle == 0 else (width // 2, height)
    result.paste(gradient.rotate(angle).resize(half, resample=BICUBIC), (0, 0))
    result.paste(gradient.rotate(angle + 180).resize(half, resample=BICUBIC), (0, height // 2) if angle == 0 else (width // 2, 0))
    return result


def _placed(part: Image.Image, size: tuple[int, int], x: int, y: int) -> Image.Image:
    mask = Image.new("L", size, "black")
    mask.paste(part, (x, y))
    return mask


def seam_tiles(u: UltimateConfig, size: tuple[int, int]) -> Tiles:
    (tile_w, tile_h), (cols, rows), padding = tile_size(u), grid(u, size), u.seams_fix_padding
    if u.seams_fix_type == BAND_PASS:
        bar, band, across = _bar(256, 256, 0), u.seams_fix_width, u.seams_fix_width + padding * 2
        row, column = bar.resize((size[0], band), resample=BICUBIC), bar.rotate(90).resize((band, size[1]), resample=BICUBIC)
        for x in range(1, cols):
            yield _placed(column, size, x * tile_w - band // 2, 0), across, size[1], padding
        for y in range(1, rows):
            yield _placed(row, size, 0, y * tile_h - band // 2), size[0], across, padding
        return

    row, column = _bar(tile_w, tile_h, 0), _bar(tile_w, tile_h, 90)
    for y in range(rows - 1):
        for x in range(cols):
            yield _placed(row, size, x * tile_w, y * tile_h + tile_h // 2), tile_w, tile_h, padding
    for y in range(rows):
        for x in range(cols - 1):
            yield _placed(column, size, x * tile_w + tile_w // 2, y * tile_h), tile_w, tile_h, padding
    if u.seams_fix_type == INTERSECTIONS:
        spot = ImageOps.invert(Image.radial_gradient("L").resize((tile_w, tile_h), resample=BICUBIC))
        for y in range(rows - 1):
            for x in range(cols - 1):
                yield _placed(spot, size, x * tile_w + tile_w // 2, y * tile_h + tile_h // 2), tile_w, tile_h, 0


def ultimate_params(u: UltimateConfig) -> dict:
    """The entries of the PNG text."""
    width, height = tile_size(u)
    prefix = "Ultimate SD upscale"
    return {f"{prefix} upscaler": u.upscaler, f"{prefix} tile_width": width, f"{prefix} tile_height": height,
            f"{prefix} mask_blur": u.mask_blur, f"{prefix} padding": u.padding}


def run_tiles(image: Image.Image, config: GenerationConfig, tiles: Tiles, mask_blur: int, denoising_strength: float,
              generate: Callable[[GenerationConfig], Image.Image | None], interrupted: Callable) -> Image.Image:
    """generate: runs one img2img request, returns None if it was stopped before there was an image."""
    for mask, width, height, padding in tiles:
        if interrupted():
            break
        tile = replace(config.img2img, images=(image,), mask=mask, mask_blur_x=mask_blur, mask_blur_y=mask_blur, inpainting_fill=1,
                       inpaint_full_res=True, inpaint_full_res_padding=padding, denoising_strength=denoising_strength)
        image = generate(replace(config, ultimate=None, width=width, height=height, batch_size=1, n_iter=1, img2img=tile)) or image
    return image
