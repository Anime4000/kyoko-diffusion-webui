"""Runs the requests of a Kyoko parity dump here and reports the first stage that differs.

python -m tools.compare_dumps <folder> --ckpt-dir <folder> [--lora-dir <folder>] [--limit N]
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from kyoko.config import EngineSettings, GenerationConfig
from kyoko.engine.lora import LoraLibrary, parse_prompts
from kyoko.engine.pipeline import Pipeline
from kyoko.prompt.chunks import tokenize_line

STAGES = ["tokens", "uncond", "cond", "noise", "sigmas", "unet_input", "unet", "latent", "image"]


@dataclass
class Difference:
    stage: str
    name: str
    text: str
    largest: float = float("inf")


def flatten(name, schedules, out):
    out[f"{name}/end_at_step"] = torch.tensor([x.end_at_step for x in schedules])
    for i, x in enumerate(schedules):
        for key in ("crossattn", "vector"):
            out[f"{name}/{i}/{key}"] = x.cond[key]


def run(pipeline: Pipeline, config: GenerationConfig, settings: EngineSettings):
    """Returns (tensors named as in the dump, image, warnings)."""
    out = {}

    def record(name, value):
        if name == "cond":
            for i, part in enumerate(value.batch[0]):
                flatten(f"cond/{i}", part.schedules, out)
        elif name == "uncond":
            flatten("uncond", value[0], out)
        elif name == "unet" and "unet" not in out:
            out["unet_input"], out["unet"] = value["x"].to(pipeline.dtype), value["out"].clone()
        elif name in ("noise", "sigmas", "latent"):
            out[name] = value.clone()

    result = pipeline.txt2img(config, settings, record=record)
    texts = {"prompt": parse_prompts([config.prompt])[0][0], "negative": config.negative_prompt}
    for name, text in texts.items():
        for encoder, tokenizer in zip("lg", pipeline.tokenizers):
            chunks, _ = tokenize_line(text, tokenizer, settings, pipeline.embeddings.find)
            out[f"tokens/{name}/{encoder}"] = torch.tensor([chunk.tokens for chunk in chunks])
            out[f"tokens/{name}/{encoder}/weights"] = torch.tensor([chunk.multipliers for chunk in chunks])
    return {name: value.cpu() for name, value in out.items()}, result.images[0], result.warnings


def compare(theirs: dict, mine: dict, their_image, my_image) -> list[Difference]:
    """In the order of the stages. Empty when everything is equal."""
    found = []
    for stage in STAGES[:-1]:
        for name in sorted(n for n in {*theirs, *mine} if n.split("/")[0] == stage):
            a, b = theirs.get(name), mine.get(name)
            if a is None or b is None:
                found.append(Difference(stage, name, "missing in A1111" if a is None else "missing here"))
            elif a.shape != b.shape:
                found.append(Difference(stage, name, f"shape {tuple(a.shape)} in A1111, {tuple(b.shape)} here"))
            elif not torch.equal(a.double(), b.double()):
                gap = (a.double() - b.double()).abs()
                found.append(Difference(stage, name, f"max {gap.max():.3g}, mean {gap.mean():.3g}, "
                                        f"{(gap > 0).double().mean():.1%} of values", gap.max().item()))
    a, b = (np.asarray(image.convert("RGB")).astype(int) for image in (their_image, my_image))
    if a.shape != b.shape:
        found.append(Difference("image", "image", f"size {a.shape} in A1111, {b.shape} here"))
    elif not np.array_equal(a, b):
        gap = np.abs(a - b)
        found.append(Difference("image", "image", f"max {gap.max()} of 255, mean {gap.mean():.3g}, "
                                f"{(gap.max(axis=2) > 0).mean():.1%} of pixels", float(gap.max())))
    return found


def load_dump(path: Path):
    with safe_open(path, framework="pt") as file:
        return json.loads(file.metadata()["run"]), {name: file.get_tensor(name) for name in file.keys()}


def check_setup(info: dict) -> list[str]:
    """Reasons why the images cannot be expected to be equal."""
    problems = []
    if info["torch"] != torch.__version__:
        problems.append(f"Torch is {info['torch']} in A1111 and {torch.__version__} here")
    if info["attention"] != "sdp-no-mem":
        problems.append(f"attention in A1111 is {info['attention']}, expected sdp-no-mem")
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    if info["gpu"] != gpu:
        problems.append(f"GPU is {info['gpu']} in A1111 and {gpu} here")
    if info["dtype"] != "torch.float16":
        problems.append(f"A1111 ran in {info['dtype']}")
    if info["vae"]:
        problems.append(f"A1111 used the separate VAE {info['vae']}")
    if info["token_merging"]:
        problems.append("token merging is on in A1111")
    return problems


def find_checkpoint(folder: Path, name: str) -> Path:
    found = [path for path in folder.rglob("*.safetensors") if path.stem == name]
    if not found:
        raise SystemExit(f"Checkpoint {name} not found in {folder}")
    return found[0]


def write_report(rows, folder: Path):
    lines = ["<!doctype html><meta charset=utf-8><title>Parity report</title>",
             "<style>body{font-family:sans-serif;margin:24px}img{width:100%}td{vertical-align:top;width:33%}table{width:100%}</style>",
             "<h1>Parity report</h1><p>Left A1111, middle this engine, right the difference times 16.</p><table>"]
    for name, title, first in rows:
        lines.append(f"<tr><td colspan=3><b>{html.escape(name)}</b> {html.escape(title)}<br>{html.escape(first)}</td></tr><tr>"
                     + "".join(f"<td><img loading=lazy src='{name}-{part}.png'></td>" for part in ("a1111", "kyoko", "diff")) + "</tr>")
    (folder / "report.html").write_text("\n".join([*lines, "</table>"]), encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m tools.compare_dumps", description=__doc__.splitlines()[0])
    p.add_argument("folder", type=Path)
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--lora-dir", type=Path)
    p.add_argument("--limit", type=int, help="only the first N runs")
    p.add_argument("--out", type=Path, default=Path("outputs/parity"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    files = sorted(args.folder.glob("*.safetensors"))[:args.limit]
    if not files:
        raise SystemExit(f"No dumps in {args.folder}")
    out = args.out / args.folder.name
    out.mkdir(parents=True, exist_ok=True)
    known = {f.name for f in fields(EngineSettings)}
    pipeline, loaded, seen, rows, first_stages = None, None, set(), [], Counter()

    for path in files:
        info, theirs = load_dump(path)
        for problem in check_setup(info):
            if problem not in seen:
                print(f"Warning: {problem}")
                seen.add(problem)
        if loaded != info["checkpoint"]:
            pipeline = None
            pipeline = Pipeline.load(find_checkpoint(args.ckpt_dir, info["checkpoint"]), args.device, args.out / "hashes.json",
                                     loras=LoraLibrary(args.lora_dir) if args.lora_dir else None)
            loaded = info["checkpoint"]
            if pipeline.model_hash != info["checkpoint_hash"]:
                raise SystemExit(f"{loaded}: the file here has the hash {pipeline.model_hash}, A1111 used {info['checkpoint_hash']}")
        config = GenerationConfig(**info["config"])
        settings = EngineSettings(**{k: v for k, v in info["settings"].items() if k in known})
        mine, image, warnings = run(pipeline, config, settings)
        their_image = Image.open(path.with_suffix(".png")).convert("RGB")
        found = compare(theirs, mine, their_image, image)

        title = f"{config.sampler_name}, seed {config.seed}, LoRA {'yes' if '<lora:' in config.prompt else 'no'}"
        first = f"first difference: {found[0].name}, {found[0].text}" if found else "equal"
        first_stages[found[0].stage if found else "equal"] += 1
        print(f"{path.stem} {title}: {first}")
        for warning in warnings:
            print(f"    Warning: {warning}")
        if found and found[-1].stage == "image":
            print(f"    image: {found[-1].text}")
        rows.append((path.stem, title, first + (f". Image: {found[-1].text}" if found and found[-1].stage == "image" else "")))
        their_image.save(out / f"{path.stem}-a1111.png")
        image.save(out / f"{path.stem}-kyoko.png")
        gap = np.abs(np.asarray(their_image).astype(int) - np.asarray(image).astype(int)) if image.size == their_image.size else np.zeros((8, 8, 3))
        Image.fromarray(np.clip(gap * 16, 0, 255).astype(np.uint8)).save(out / f"{path.stem}-diff.png")

    write_report(rows, out)
    print("\nFirst stage that differs:")
    for stage in [*STAGES, "equal"]:
        if first_stages[stage]:
            print(f"  {stage}: {first_stages[stage]} of {len(files)}")
    print(f"Report: {out / 'report.html'}")
    return 0 if set(first_stages) == {"equal"} else 1


if __name__ == "__main__":
    sys.exit(main())
