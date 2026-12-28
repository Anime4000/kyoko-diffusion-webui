"""Prepares the image and the mask for img2img, and joins the result with the original.

Ported from:
- AUTOMATIC1111/stable-diffusion-webui modules/processing.py, masking.py, images.py (AGPL-3.0)
- opencv/opencv modules/imgproc/src/smooth.dispatch.cpp, GaussianBlur() for 8 bit images (Apache-2.0)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from kyoko.config import EngineSettings, GenerationConfig
from kyoko.engine.upscale import UpscalerLibrary, resize_image


# --- masks ----------------------------------------------------------------------------------------

def binary_mask(image: Image.Image, round_alpha=True) -> Image.Image:
    """A transparent image is a mask by its alpha channel, any other by its brightness."""
    if image.mode == "RGBA" and image.getextrema()[-1] != (255, 255):
        image = image.split()[-1].convert("L")
        return image.point(lambda x: 255 if x > 128 else 0) if round_alpha else image
    return image.convert("L")


def blur_kernel(size: int, sigma: float) -> np.ndarray:
    """In 1/256. Rounding errors are carried to the next value, so that the sum is 256."""
    x = np.arange(size) - (size - 1) / 2
    kernel = np.exp(-0.5 * x * x / (sigma * sigma))
    kernel = kernel / kernel.sum() * 256
    result, error, half = np.zeros(size, dtype=np.int64), 0.0, size // 2
    for i in range(half):
        wanted = kernel[i] + error
        result[i] = result[size - 1 - i] = np.rint(wanted)
        error = wanted - result[i]
    result[half] = 256 - result.sum()
    return result


def gaussian_blur(pixels: np.ndarray, size: int, sigma: float, axis: int) -> np.ndarray:
    """cv2.GaussianBlur() of an 8 bit image along one axis."""
    kernel, half = blur_kernel(size, sigma), size // 2
    pixels = np.moveaxis(pixels, axis, 0).astype(np.int32)
    length = pixels.shape[0]
    pixels = np.pad(pixels, [(half, half)] + [(0, 0)] * (pixels.ndim - 1), "reflect" if length > 1 else "edge")
    total = pixels[half:half + length] * int(kernel[half])
    for i in range(half):
        total += (pixels[i:i + length] + pixels[size - 1 - i:size - 1 - i + length]) * int(kernel[i])
    return np.moveaxis(((total + 128) >> 8).astype(np.uint8), 0, axis)


def blur_mask(mask: Image.Image, blur_x: int, blur_y: int) -> Image.Image:
    for blur, axis in ((blur_x, 1), (blur_y, 0)):
        if blur > 0:
            mask = Image.fromarray(gaussian_blur(np.array(mask), 2 * int(2.5 * blur + 0.5) + 1, blur, axis))
    return mask


def crop_region(mask: Image.Image, pad: int = 0) -> tuple[int, int, int, int] | None:
    """The box around everything that is not black."""
    box = mask.getbbox()
    if not box:
        return None
    x1, y1, x2, y2 = box
    return max(x1 - pad, 0), max(y1 - pad, 0), min(x2 + pad, mask.size[0]), min(y2 + pad, mask.size[1])


def _grow(low: int, high: int, wanted: float, limit: int) -> tuple[int, int]:
    more = int(wanted - (high - low))
    low -= more // 2
    high += more - more // 2
    if high >= limit:
        low, high = low - (high - limit), limit
    if low < 0:
        low, high = 0, high - low
    return low, min(high, limit)


def expand_crop_region(region, width: int, height: int, image_width: int, image_height: int) -> tuple[int, int, int, int]:
    """To the aspect ratio of width x height, as far as the image allows."""
    x1, y1, x2, y2 = region
    ratio = width / height
    if (x2 - x1) / (y2 - y1) > ratio:
        y1, y2 = _grow(y1, y2, (x2 - x1) / ratio, image_height)
    else:
        x1, x2 = _grow(x1, x2, (y2 - y1) * ratio, image_width)
    return x1, y1, x2, y2


def _without_masked(image: Image.Image, mask: Image.Image) -> Image.Image:
    result = Image.new("RGBa", image.size)
    result.paste(image.convert("RGBA").convert("RGBa"), mask=ImageOps.invert(mask.convert("L")))
    return result


def fill(image: Image.Image, mask: Image.Image) -> Image.Image:
    """Fills the masked part with the blurred colors around it."""
    result = Image.new("RGBA", image.size)
    masked = _without_masked(image, mask)
    for radius, repeats in ((256, 1), (64, 1), (16, 2), (4, 4), (2, 2), (0, 1)):
        blurred = masked.filter(ImageFilter.GaussianBlur(radius)).convert("RGBA")
        for _ in range(repeats):
            result.alpha_composite(blurred)
    return result.convert("RGB")


def flatten(image: Image.Image, background: str) -> Image.Image:
    if image.mode == "RGBA":
        result = Image.new("RGBA", image.size, background)
        result.paste(image, mask=image)
        image = result
    return image.convert("RGB")


# --- before and after -----------------------------------------------------------------------------

@dataclass
class Prepared:
    images: torch.Tensor  # 0..1, one for each image of the batch
    mask: Image.Image | None = None  # for the latent
    overlays: list[Image.Image] = field(default_factory=list)  # the original without the masked part, one for each image
    paste_to: tuple[int, int, int, int] | None = None  # x, y, width, height
    infotext: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def prepare(config: GenerationConfig, settings: EngineSettings, upscalers: UpscalerLibrary | None = None,
            interrupted: Callable = lambda: False) -> Prepared:
    c, i = config, config.img2img
    result = Prepared(None)
    info = result.infotext

    def resize(mode, image):
        return resize_image(mode, image, c.width, c.height, settings, upscalers, interrupted=interrupted)

    mask = overlay_mask = region = None
    if i.mask is not None:
        mask = binary_mask(i.mask, i.mask_round)
        if i.inpainting_mask_invert:
            mask = ImageOps.invert(mask)
            info["Mask mode"] = "Inpaint not masked"
        mask = blur_mask(mask, i.mask_blur_x, i.mask_blur_y)
        if (i.mask_blur_x > 0 or i.mask_blur_y > 0) and i.mask_blur_x == i.mask_blur_y:
            info["Mask blur"] = i.mask_blur_x

        if i.inpaint_full_res:
            overlay_mask = mask
            mask = mask.convert("L")
            region = crop_region(mask, i.inpaint_full_res_padding)
            if region:
                region = expand_crop_region(region, c.width, c.height, mask.width, mask.height)
                x1, y1, x2, y2 = region
                mask = resize(2, mask.crop(region))
                result.paste_to = x1, y1, x2 - x1, y2 - y1
                info["Inpaint area"] = "Only masked"
                info["Masked area padding"] = i.inpaint_full_res_padding
            else:
                mask = overlay_mask = None
                result.warnings.append('Unable to perform "Inpaint Only mask" because mask is blank, switch to img2img mode.')
        else:
            mask = resize(i.resize_mode, mask)
            overlay_mask = Image.fromarray(np.clip(np.array(mask).astype(np.float32) * 2, 0, 255).astype(np.uint8))

    images = []
    for image in i.images:
        image = flatten(image, settings.img2img_background_color)
        if region is None and i.resize_mode != 3:
            image = resize(i.resize_mode, image)
        if mask is not None:
            if overlay_mask.size != image.size:
                overlay_mask = resize_image(i.resize_mode, overlay_mask, image.width, image.height, settings, upscalers,
                                            interrupted=interrupted)
            result.overlays.append(_without_masked(image, overlay_mask).convert("RGBA"))
        if region is not None:
            image = resize(2, image.crop(region))
        if mask is not None and i.inpainting_fill != 1:
            image = fill(image, mask)
            if i.inpainting_fill == 0:
                info["Masked content"] = "fill"
        images.append(np.moveaxis(np.array(image).astype(np.float32) / 255.0, 2, 0))

    if len(images) == 1:
        images, result.overlays = images * c.batch_size, result.overlays * c.batch_size
    result.images, result.mask = torch.from_numpy(np.array(images)), mask
    if mask is not None and i.inpainting_fill in (2, 3):
        info["Masked content"] = {2: "latent noise", 3: "latent nothing"}[i.inpainting_fill]
    return result


def latent_mask(mask: Image.Image, latent: torch.Tensor, rounded: bool, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """(keep, change): two masks that add up to 1."""
    pixels = mask.convert("RGB").resize((latent.shape[3], latent.shape[2]))
    pixels = np.moveaxis(np.array(pixels, dtype=np.float32), 2, 0)[0] / 255
    if rounded:
        pixels = np.around(pixels)
    pixels = np.tile(pixels[None], (latent.shape[1], 1, 1))
    return tuple(torch.asarray(x).to(latent.device).type(dtype) for x in (1.0 - pixels, pixels))


def apply_overlay(image: Image.Image, paste_to, overlay: Image.Image, settings: EngineSettings,
                  upscalers: UpscalerLibrary | None = None) -> Image.Image:
    """Puts the parts that were not masked over the result."""
    if paste_to is not None:
        x, y, w, h = paste_to
        base = Image.new("RGBA", overlay.size)
        base.paste(resize_image(1, image, w, h, settings, upscalers), (x, y))
        image = base
    image = image.convert("RGBA")
    image.alpha_composite(overlay)
    return image.convert("RGB")
