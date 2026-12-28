"""Pictures in requests and answers.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/api/api.py, images.py, sd_vae_approx.py (AGPL-3.0).
"""

from __future__ import annotations

import base64
import io
import math

import numpy as np
import torch
from PIL import Image, ImageColor, ImageOps, PngImagePlugin

from kyoko.engine.infotext import exif_with

PREVIEW = [[0.3448, 0.4168, 0.4395], [-0.1953, -0.0290, 0.0250], [0.1074, 0.0886, -0.0163], [-0.3730, -0.2499, -0.2088]]
FORMATS = ("png", "jpg", "jpeg", "webp")


class ImageError(ValueError):
    pass


def decode_image(text: str) -> Image.Image:
    text = text.strip()
    if text.startswith(("http://", "https://")):
        raise ImageError("Requests not allowed")
    if text.startswith("data:image/"):
        text = text.partition(",")[2]
    try:
        image = Image.open(io.BytesIO(base64.b64decode(text)))
        image.load()
        return image
    except Exception as error:
        raise ImageError("Invalid encoded image") from error


def decode_picture(text: str) -> Image.Image:
    """As it is meant to be seen: turned as a camera says, and with the transparent color of a PNG."""
    image = ImageOps.exif_transpose(decode_image(text))
    if image.mode in ("RGB", "P") and isinstance(image.info.get("transparency"), bytes):
        image = image.convert("RGBA")
    return image


def write_image(image: Image.Image, target, options):
    """PNG, JPEG or WebP by the option samples_format, with the generation text."""
    kind = options["samples_format"].lower()
    text = image.info.get("parameters")
    if kind == "png":
        info = PngImagePlugin.PngInfo()
        if text:
            info.add_text("parameters", text)
        image.save(target, format="PNG", pnginfo=info)
    elif kind in ("jpg", "jpeg"):
        image.save(target, format="JPEG", quality=options["jpeg_quality"], exif=exif_with(text or ""))
    elif kind == "webp":
        image.save(target, format="WEBP", quality=options["jpeg_quality"], lossless=options["webp_lossless"], exif=exif_with(text or ""))
    else:
        raise ImageError("Invalid image format")


def encode_image(image: Image.Image, options) -> str:
    with io.BytesIO() as buffer:
        write_image(image, buffer, options)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def image_grid(images: list[Image.Image], batch_size: int, options) -> Image.Image:
    count = len(images)
    if options["n_rows"] > 0:
        rows = options["n_rows"]
    elif options["n_rows"] == 0:
        rows = batch_size
    elif options["grid_prevent_empty_spots"]:
        rows = math.floor(math.sqrt(count))
        while count % rows != 0:
            rows -= 1
    else:
        rows = round(math.sqrt(count))
    rows = min(rows, count)
    columns = math.ceil(count / rows)
    width, height = images[0].size
    grid = Image.new("RGB", (columns * width, rows * height), ImageColor.getcolor(options["grid_background_color"], "RGB"))
    for i, image in enumerate(images):
        grid.paste(image, (i % columns * width, i // columns * height))
    return grid


def preview_images(latents: torch.Tensor) -> list[Image.Image]:
    """A1111's "Approx cheap": a fixed color for each latent channel, 1/8 of the size. Its default method
    needs a model that is downloaded."""
    colors = torch.einsum("nlxy,lr->nrxy", latents.float(), torch.tensor(PREVIEW, device=latents.device))
    colors = torch.clamp(colors * 0.5 + 0.5, min=0.0, max=1.0).cpu().numpy()
    return [Image.fromarray((255.0 * np.moveaxis(x, 0, 2)).astype(np.uint8)) for x in colors]
