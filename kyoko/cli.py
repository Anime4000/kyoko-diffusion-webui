"""python -m kyoko.cli --ckpt model.safetensors --prompt "a lighthouse at sunset" """

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

from kyoko.config import EngineSettings, GenerationConfig, HiresConfig, Img2ImgConfig, ThresholdConfig, UltimateConfig


def parse_settings(items: list[str]) -> dict:
    """NAME=VALUE with the type of the field in EngineSettings."""
    known = {f.name: type(f.default) for f in fields(EngineSettings)}
    result = {}
    for item in items:
        name, separator, value = item.partition("=")
        if not separator or name not in known:
            raise SystemExit(f"--set {item}: expected NAME=VALUE, NAME one of: {', '.join(known)}")
        kind = known[name]
        if kind is bool:
            if value.lower() not in ("true", "false"):
                raise SystemExit(f"--set {item}: expected true or false")
            result[name] = value.lower() == "true"
        else:
            try:
                result[name] = kind(value)
            except ValueError:
                raise SystemExit(f"--set {item}: expected {kind.__name__}") from None
    return result


def next_number(folder: Path) -> int:
    """Counts files of every type: 00007-123.png and 00007-123.jpg are the same number."""
    numbers = [int(m[1]) for path in folder.iterdir() if (m := re.match(r"(\d+)-", path.name))]
    return max(numbers, default=-1) + 1


def build_parser() -> argparse.ArgumentParser:
    defaults = GenerationConfig()
    p = argparse.ArgumentParser(prog="python -m kyoko.cli", description="SDXL txt2img and img2img.")
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative", default="", dest="negative_prompt")
    p.add_argument("--width", type=int, default=defaults.width)
    p.add_argument("--height", type=int, default=defaults.height)
    p.add_argument("--steps", type=int, default=defaults.steps)
    p.add_argument("--cfg", type=float, default=defaults.cfg_scale, dest="cfg_scale")
    p.add_argument("--sampler", default=defaults.sampler_name, dest="sampler_name")
    p.add_argument("--scheduler", default=defaults.scheduler)
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--batch-count", type=int, default=1, dest="n_iter")
    p.add_argument("--lora-dir", type=Path)
    p.add_argument("--embeddings-dir", type=Path)
    p.add_argument("--wildcards-dir", type=Path, help="name.txt gives a random line for __name__ in a prompt")
    hires, h = p.add_argument_group("Hires fix"), HiresConfig()
    hires.add_argument("--hires", type=float, metavar="SCALE", help="a second pass at this scale, e.g. 1.5")
    hires.add_argument("--hires-upscaler", default="Latent", help='"Latent", "Lanczos" or a model of --upscaler-dir')
    hires.add_argument("--hires-steps", type=int, default=h.steps, help="0 = as in the first pass")
    p.add_argument("--denoising-strength", type=float, default=h.denoising_strength, help="for Hires fix and img2img")
    p.add_argument("--upscaler-dir", type=Path, action="append", default=[], help="folder with ESRGAN models")
    img2img = p.add_argument_group("img2img")
    img2img.add_argument("--init-image", type=Path, help="start from this image")
    img2img.add_argument("--resize-mode", type=int, choices=range(4), default=0,
                         help="0 just resize, 1 crop and resize, 2 resize and fill, 3 just resize (latent)")
    img2img.add_argument("--mask", type=Path, help="inpaint: only the white part changes")
    img2img.add_argument("--mask-blur", type=int, default=4)
    img2img.add_argument("--mask-content", type=int, choices=range(4), default=1, help="0 fill, 1 original, 2 latent noise, 3 latent nothing")
    img2img.add_argument("--only-masked", type=int, metavar="PADDING", help="generate only the area around the mask, with this many pixels around it")
    ultimate, u = p.add_argument_group("Ultimate SD upscale"), UltimateConfig()
    ultimate.add_argument("--ultimate", type=float, metavar="SCALE", help="enlarge --init-image and redraw it in tiles, e.g. 2")
    ultimate.add_argument("--ultimate-upscaler", default="Lanczos", help='"Lanczos", "Nearest" or a model of --upscaler-dir')
    ultimate.add_argument("--ultimate-tile", type=int, default=1024, help="width and height of a tile")
    ultimate.add_argument("--ultimate-padding", type=int, default=u.padding)
    ultimate.add_argument("--ultimate-seams", type=int, choices=range(4), default=u.seams_fix_type,
                          help="0 none, 1 band pass, 2 half tile offset pass, 3 half tile offset pass + intersections")
    p.add_argument("--mimic-scale", type=float, metavar="CFG", help="dynamic thresholding: a high --cfg with the contrast of this one, e.g. 7")
    p.add_argument("--mimic-percentile", type=float, default=100.0, help="dynamic thresholding: lower it to about 97 if the image is washed out")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="an EngineSettings field, e.g. randn_source=CPU")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--device", default="cuda")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    settings = EngineSettings(**parse_settings(args.set))
    names = {f.name for f in fields(GenerationConfig)}
    config = GenerationConfig(**{k: v for k, v in vars(args).items() if k in names and k not in ("hires", "ultimate")})
    if args.hires:
        config = replace(config, hires=HiresConfig(args.denoising_strength, args.hires, upscaler=args.hires_upscaler, steps=args.hires_steps))

    if args.mimic_scale is not None:
        config = replace(config, dynamic_thresholding=ThresholdConfig(args.mimic_scale, args.mimic_percentile))
    if args.ultimate:
        config = replace(config, ultimate=UltimateConfig(args.ultimate_tile, padding=args.ultimate_padding, upscaler=args.ultimate_upscaler,
                                                         seams_fix_type=args.ultimate_seams, target_size_type=2, custom_scale=args.ultimate))

    if args.init_image:
        from PIL import Image, ImageOps
        try:
            image, mask = (ImageOps.exif_transpose(Image.open(path)) if path else None for path in (args.init_image, args.mask))
        except OSError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        config = replace(config, img2img=Img2ImgConfig(
            (image,), args.denoising_strength, args.resize_mode, mask, args.mask_blur, args.mask_blur, inpainting_fill=args.mask_content,
            inpaint_full_res=args.only_masked is not None, inpaint_full_res_padding=args.only_masked or 0))
    elif args.mask:
        print("Error: --mask needs --init-image", file=sys.stderr)
        return 1

    # torch is slow to import: check the arguments first
    from kyoko.engine.checkpoint import CheckpointError
    from kyoko.engine.infotext import save_png
    from kyoko.engine.lora import LoraError, LoraLibrary
    from kyoko.engine.pipeline import GenerationError, Pipeline, check_config
    from kyoko.engine.upscale import UpscalerLibrary

    try:
        check_config(config)
        start = time.perf_counter()
        library = LoraLibrary(args.lora_dir) if args.lora_dir else None
        pipeline = Pipeline.load(args.ckpt, args.device, hash_cache=args.out / "hashes.json", loras=library,
                                 embeddings=args.embeddings_dir, upscalers=UpscalerLibrary(args.upscaler_dir, args.device), wildcards=args.wildcards_dir)
        print(f"Loaded in {time.perf_counter() - start:.1f} s")
        start = time.perf_counter()
        result = pipeline.generate(config, settings)
    except (CheckpointError, GenerationError, LoraError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Generated {len(result.images)} in {time.perf_counter() - start:.1f} s")
    for warning in result.warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    args.out.mkdir(parents=True, exist_ok=True)
    number = next_number(args.out)
    for i, (image, text, seed) in enumerate(zip(result.images, result.infotexts, result.seeds)):
        path = args.out / f"{number + i:05}-{seed}.png"
        save_png(image, path, text)
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
