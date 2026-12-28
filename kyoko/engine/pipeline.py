"""txt2img with Hires fix, img2img, inpainting and tiled upscaling: prompts and images to images.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/processing.py, sd_samplers_common.py,
devices.py (AGPL-3.0).
"""

from __future__ import annotations

import contextlib
import random
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image

from kyoko.config import EngineSettings, GenerationConfig, HiresConfig
from kyoko.engine import lora
from kyoko.engine.checkpoint import SDXLModel, load_checkpoint
from kyoko.engine.denoiser import CFGDenoiser, ModelDenoiser, UNetRunner, autocast
from kyoko.engine.dynthres import MODES, STARTPOINTS, VARIABILITIES, threshold_params
from kyoko.engine.hashes import file_sha256
from kyoko.engine.img2img import Prepared, apply_overlay, flatten, latent_mask, prepare
from kyoko.engine.infotext import create_infotext, hires_params, model_params, number, sampling_params
from kyoko.engine.rng import ImageRNG
from kyoko.engine.samplers import img2img_steps, sample, sample_img2img
from kyoko.engine.schedule import SAMPLERS_MAP, SCHEDULERS_MAP, DiscreteSchedule, get_sigmas, model_alphas_cumprod
from kyoko.engine.text import Conditioner, EmbeddingDatabase
from kyoko.engine.ultimate import NO_FIX, NO_REDRAW, enlarge, redraw_tiles, run_tiles, seam_tiles, target_size, tile_size, ultimate_params
from kyoko.engine.upscale import LATENT_MODES, UpscaleError, UpscalerLibrary, resize_image
from kyoko.engine.vae import SCALE_FACTOR
from kyoko.prompt import parser
from kyoko.prompt.tokenizers import ClipGTokenizer, ClipLTokenizer
from kyoko.prompt.wildcards import WildcardError, replace_wildcards


class GenerationError(RuntimeError):
    pass


@dataclass
class Result:
    images: list[Image.Image] = field(default_factory=list)
    infotexts: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)  # as used: with the wildcards replaced
    negative_prompts: list[str] = field(default_factory=list)
    seeds: list[int] = field(default_factory=list)
    subseeds: list[int] = field(default_factory=list)
    extra: dict = field(default_factory=dict)  # entries of the PNG text that are not in the request
    warnings: list[str] = field(default_factory=list)


@contextlib.contextmanager
def tf32():
    """A1111 allows TF32. It changes float32 matmul, so the float32 VAE."""
    before = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before


class Monitor:
    """Follows a run and can stop it. Called from the thread that generates."""

    def interrupted(self) -> bool:
        return False

    def pass_started(self, steps: int):
        pass

    def step(self, i: int, preview: torch.Tensor):
        """preview: denoised latents without guidance."""

    def pass_done(self):
        """After every batch, with Hires fix twice."""


class _Interrupted(Exception):
    pass


@dataclass
class _Run:
    """What stays the same during one request."""

    settings: EngineSettings
    monitor: Monitor
    record: Callable
    use_loras: bool
    empty_prompt: torch.Tensor | None
    warnings: list[str]

    def warn(self, messages: list[str]):
        self.warnings += [m for m in dict.fromkeys(messages) if m not in self.warnings]


@dataclass
class Prompts:
    """One of each per image, with the wildcards replaced."""

    prompt: list[str]
    negative_prompt: list[str]
    hires_prompt: list[str]
    hires_negative_prompt: list[str]
    infotext: dict = field(default_factory=dict)

    def batch(self, part: slice) -> Prompts:
        return Prompts(self.prompt[part], self.negative_prompt[part], self.hires_prompt[part], self.hires_negative_prompt[part], self.infotext)

    def infotext_of(self, i: int, hires: bool) -> dict:
        """The entries that differ between the images of a batch."""
        if not hires:
            return {}
        return {"Hires prompt": self.hires_prompt[i] if self.hires_prompt[i] != self.prompt[i] else None,
                "Hires negative prompt": self.hires_negative_prompt[i] if self.hires_negative_prompt[i] != self.negative_prompt[i] else None}


def add_second_pass(first: dict, second: dict) -> dict:
    """Joins the entries for the PNG text of both passes."""
    second = dict(second)
    schedule = second.pop("Schedule type", None)
    if schedule not in (None, first.get("Schedule type")):
        first = {**first, "Hires schedule type": schedule}
    hashes = [x["Lora hashes"] for x in (first, second) if "Lora hashes" in x]
    if hashes:
        second["Lora hashes"] = ", ".join(dict.fromkeys(", ".join(hashes).split(", ")))
    return {**first, **second}


def _nothing(name, value):
    pass


def to_images(decoded: torch.Tensor) -> list[Image.Image]:
    """decoded: -1..1, on the CPU. Truncates, does not round."""
    decoded = torch.clamp((decoded.float() + 1.0) / 2.0, min=0.0, max=1.0)
    return [Image.fromarray((255.0 * np.moveaxis(x.numpy(), 0, 2)).astype(np.uint8)) for x in decoded]


def hires_size(width: int, height: int, hires: HiresConfig) -> tuple[int, int, int, int]:
    """(width, height, truncate_x, truncate_y): the size to scale to, and what is then cut from the latent."""
    x, y = hires.resize_x, hires.resize_y
    if x == 0 and y == 0:
        return int(width * hires.scale), int(height * hires.scale), 0, 0
    if y == 0:
        return x, x * height // width, 0, 0
    if x == 0:
        return y * width // height, y, 0, 0
    to_x, to_y = (x, x * height // width) if width / height < x / y else (y * width // height, y)
    return to_x, to_y, (to_x - x) // 8, (to_y - y) // 8


def second_pass(config: GenerationConfig) -> GenerationConfig:
    """What the second pass of Hires fix uses."""
    c, h = config, config.hires
    width, height, _, _ = hires_size(c.width, c.height, h)
    return replace(c, prompt=h.prompt or c.prompt, negative_prompt=h.negative_prompt or c.negative_prompt, width=width, height=height,
                   steps=h.steps or c.steps, sampler_name=h.sampler_name or c.sampler_name, scheduler=h.scheduler or c.scheduler,
                   dynamic_thresholding=None if h.sampler_name else c.dynamic_thresholding)  # as in A1111


def check_config(config: GenerationConfig):
    for c in (config, second_pass(config)) if config.hires else (config,):
        if c.sampler_name not in SAMPLERS_MAP:
            raise GenerationError(f"Unknown sampler {c.sampler_name!r}. Available: {', '.join(SAMPLERS_MAP)}")
        if c.scheduler not in SCHEDULERS_MAP:
            labels = dict.fromkeys(s.label for s in SCHEDULERS_MAP.values())
            raise GenerationError(f"Unknown scheduler {c.scheduler!r}. Available: {', '.join(labels)}")
    for name in ("width", "height"):
        value = getattr(config, name)
        if value < 64:  # the image size is rounded down to a multiple of 8, as in A1111
            raise GenerationError(f"{name} is {value}. It must be at least 64.")
    for name in ("steps", "batch_size", "n_iter"):
        if getattr(config, name) < 1:
            raise GenerationError(f"{name} must be at least 1.")
    if config.hires:
        h = config.hires
        if min(hires_size(config.width, config.height, h)[:2]) < 64:
            raise GenerationError("Hires fix: the size must be at least 64.")
        if not 0 <= h.denoising_strength <= 1:
            raise GenerationError("denoising_strength must be between 0 and 1.")
        if h.steps < 0:
            raise GenerationError("Hires fix: steps must not be negative.")
    if config.img2img:
        i = config.img2img
        if config.hires:
            raise GenerationError("Hires fix is only for txt2img.")
        if not 0 <= i.denoising_strength <= 1:
            raise GenerationError("denoising_strength must be between 0 and 1.")
        if not 1 <= len(i.images) <= config.batch_size:
            raise GenerationError(f"bad number of images passed: {len(i.images)}; expecting {config.batch_size} or less")
        if i.resize_mode not in range(4) or i.inpainting_fill not in range(4):
            raise GenerationError("resize_mode and inpainting_fill must be 0, 1, 2 or 3.")
        if min(i.mask_blur_x, i.mask_blur_y, i.inpaint_full_res_padding) < 0:
            raise GenerationError("mask_blur and inpaint_full_res_padding must not be negative.")
    if config.dynamic_thresholding:
        t = config.dynamic_thresholding
        for value, allowed in ((t.mimic_mode, MODES), (t.cfg_mode, MODES), (t.scaling_startpoint, STARTPOINTS), (t.variability_measure, VARIABILITIES)):
            if value not in allowed:
                raise GenerationError(f"Dynamic thresholding: {value!r} is not one of {', '.join(allowed)}")
        if not 0 <= t.threshold_percentile <= 100:
            raise GenerationError("Dynamic thresholding: the percentile must be between 0 and 100.")
    if config.ultimate:
        u = config.ultimate
        if not config.img2img:
            raise GenerationError("Ultimate SD upscale is only for img2img.")
        if min(u.tile_width, u.tile_height) < 0 or min(tile_size(u)) < 64:
            raise GenerationError("Ultimate SD upscale: tiles must be at least 64 pixels wide and high.")
        if min(u.mask_blur, u.padding, u.seams_fix_mask_blur, u.seams_fix_padding) < 0 or u.seams_fix_width < 1:
            raise GenerationError("Ultimate SD upscale: blur, padding and width must not be negative.")
        if u.seams_fix_type == 1 and u.seams_fix_width + 2 * u.seams_fix_padding < 64:
            raise GenerationError("Ultimate SD upscale: a band pass needs width + 2 x padding of at least 64.")
        if not 0 <= u.seams_fix_denoise <= 1:
            raise GenerationError("denoising_strength must be between 0 and 1.")
        if u.redraw_mode not in range(3) or u.seams_fix_type not in range(4) or u.target_size_type not in range(3):
            raise GenerationError("Ultimate SD upscale: unknown redraw, seams fix or target size type.")
        if min(target_size(config, config.img2img.images[0])) < 64:
            raise GenerationError("Ultimate SD upscale: the target size must be at least 64.")


class Pipeline:
    def __init__(self, model: SDXLModel, device="cuda", loras: lora.LoraLibrary | None = None,
                 embeddings: str | Path | None = None, model_hash: str | None = None, upscalers: UpscalerLibrary | None = None,
                 wildcards: str | Path | None = None):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.loras = loras
        self.model_hash = model_hash
        self.wildcards = Path(wildcards) if wildcards else None
        self.upscalers = upscalers or UpscalerLibrary(device=device)
        self.tokenizers = ClipLTokenizer(), ClipGTokenizer()
        self.embeddings = EmbeddingDatabase(self.tokenizers[0])
        if embeddings and Path(embeddings).is_dir():
            self.embeddings.load_dir(embeddings)
        self.merger = lora.LoraMerger(model.unet, model.clip_l, model.clip_g)
        self.loaded_loras: dict[Path, tuple[float, lora.Lora]] = {}
        self.empty_prompt = None

    @classmethod
    def load(cls, path: str | Path, device="cuda", hash_cache: str | Path | None = None, **kwargs) -> Pipeline:
        dtype = torch.float32 if torch.device(device).type == "cpu" else torch.float16
        model = load_checkpoint(path, dtype, dtype, device)
        return cls(model, device, model_hash=file_sha256(path, hash_cache)[:10], **kwargs)

    # --- parts ------------------------------------------------------------------------------------

    @property
    def dtype(self):
        return self.model.unet.dtype

    def _apply_loras(self, tags: list[lora.LoraTag], warnings: list[str]) -> dict[str, str]:
        """Merges the LoRAs. Returns the "Lora hashes" entry."""
        for _, loaded in self.loaded_loras.values():
            for name, embedding in loaded.embeddings.items():
                if self.embeddings.by_name.get(name) is embedding:
                    self.embeddings.remove(name)

        wanted, hashes, keep = [], {}, {}
        for tag in tags:
            file = self.loras.find(tag.name) if self.loras else None
            if file is None:
                warnings.append(f"LoRA not found: {tag.name}")
                continue
            changed = file.path.stat().st_mtime
            known = keep.get(file.path) or self.loaded_loras.get(file.path)
            if known is None or known[0] != changed:
                try:
                    known = changed, lora.load_lora(file, self.merger.layers)
                except lora.LoraError as error:
                    warnings.append(f"LoRA {tag.name} is not used: {error}")
                    continue
            keep[file.path] = known
            loaded = known[1]
            if not loaded.layers and not loaded.embeddings:
                warnings.append(f"LoRA {tag.name} has no SDXL layers")
            wanted.append((loaded, tag))
            hashes[tag.name.replace(":", "").replace(",", "")] = file.short_hash
        self.loaded_loras = keep

        for name, count in self.merger.apply(wanted).items():
            warnings.append(f"LoRA {name}: {count} layers do not fit this model")
        for loaded, _ in wanted:
            for name, embedding in loaded.embeddings.items():
                if name not in self.embeddings.by_name:
                    self.embeddings.add(embedding)
        return {"Lora hashes": ", ".join(f"{k}: {v}" for k, v in hashes.items())} if hashes else {}

    def _conditioner(self, settings):
        return Conditioner(self.model.clip_l, self.model.clip_g, *self.tokenizers, settings, self.embeddings.find)

    def _encode(self, prompts, negative_prompts, config, settings, steps, hires_steps=None):
        """Returns (cond, uncond, entries for the PNG text). Steps are counted in UNet calls.
        hires_steps: for the second pass, where `steps` are those of the first."""
        conditioner = self._conditioner(settings)
        size = {"width": config.width, "height": config.height}
        arguments = steps, hires_steps, settings.use_old_scheduling
        negative = parser.SdConditioning(negative_prompts, is_negative_prompt=True, **size)
        with autocast(self.dtype, self.device):
            uncond = parser.get_learned_conditioning(conditioner, negative, *arguments)
            cond = parser.get_multicond_learned_conditioning(conditioner, parser.SdConditioning(prompts, **size), *arguments)

        info = {}
        if settings.use_old_scheduling:
            old, new = (parser.get_learned_conditioning_prompt_schedules([*prompts, *negative_prompts], steps, hires_steps, x)
                        for x in (False, True))
            if old != new:
                info["Old prompt editing timelines"] = True
        used = [e for e in conditioner.used_embeddings.values() if e.short_hash]
        if used:
            info["TI hashes"] = ", ".join(f"{e.name.replace(':', '').replace(',', '')}: {e.short_hash}" for e in used)
        if conditioner.has_emphasis and settings.emphasis != "Original":
            info["Emphasis"] = settings.emphasis
        return cond, uncond, info

    def _get_empty_prompt(self, settings):
        """Only for settings.pad_cond_uncond. A1111 encodes it once, without LoRA."""
        if settings.pad_cond_uncond and self.empty_prompt is None:
            self.merger.apply([])
            with autocast(self.dtype, self.device):
                self.empty_prompt = self._conditioner(settings).get_learned_conditioning([""])["crossattn"]
        return self.empty_prompt

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """One image at a time. Changes the VAE to float32 for good if float16 gives NaN."""
        vae = self.model.vae
        result = []
        for i in range(latents.shape[0]):
            while True:
                dtype = next(vae.parameters()).dtype
                x = vae.decode(1.0 / SCALE_FACTOR * latents[i:i + 1].to(dtype))[0]
                if not torch.isnan(x[0, 0, 0]):
                    break
                if dtype == torch.float32:
                    raise GenerationError("The VAE produced NaN.")
                vae.to(torch.float32)
            result.append(x.cpu())
        return torch.stack(result)

    def encode(self, images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """images: 0..1. One image at a time. generator: on the CPU, whatever settings.randn_source is."""
        vae = self.model.vae
        result = []
        for i in range(images.shape[0]):
            noise = None
            while True:
                weight = next(vae.parameters())
                x = images[i:i + 1].to(weight.device, weight.dtype) * 2 - 1
                if noise is None:
                    noise = torch.randn((1, 4, *(vae.latent_size(n) for n in x.shape[2:])), generator=generator).to(weight.device)
                latent = SCALE_FACTOR * vae.encode(x, noise)
                if not torch.isnan(latent[0, 0, 0, 0]):
                    break
                if weight.dtype == torch.float32:
                    raise GenerationError("The VAE produced NaN.")
                vae.to(torch.float32)  # A1111 does this only when decoding
            result.append(latent)
        return torch.cat(result)

    # --- one pass ---------------------------------------------------------------------------------

    def _replace_wildcards(self, config: GenerationConfig, settings, seeds: list[int], warnings: list[str]) -> Prompts:
        """For all images of the request."""
        second = second_pass(config) if config.hires else config
        before = {"prompt": config.prompt, "negative prompt": config.negative_prompt,
                  "hr prompt": second.prompt, "hr negative prompt": second.negative_prompt}
        found = []
        after = [replace_wildcards([text] * len(seeds), seeds, self.wildcards, settings, found) for text in before.values()]
        warnings += [x for x in dict.fromkeys(found) if x not in warnings]
        info = {}
        if settings.wildcards_write_infotext:
            for (name, text), texts in zip(before.items(), after):
                if text != texts[0] and info.get(f"Wildcard {name.removeprefix('hr ')}") != text:
                    info[f"Wildcard {name}"] = text
        return Prompts(*after, info)

    def _prompts(self, run: _Run, config: GenerationConfig, prompts: list[str], negative_prompts: list[str], first_steps: int | None = None):
        """Merges the LoRAs and encodes the prompts of a batch. first_steps: of the first pass, for the second.
        Returns (cond, uncond, entries for the PNG text)."""
        c = config
        if run.use_loras and any(lora.parse_prompts([x])[1] != lora.parse_prompts(prompts[:1])[1] for x in prompts[1:]):
            run.warn(["The images of a batch got different LoRAs. As in A1111, those of the first image are used for the whole batch. Use batch size 1."])
        prompts, tags = lora.parse_prompts(prompts)
        warnings = []
        info = self._apply_loras(tags if run.use_loras else [], warnings)
        run.warn(warnings)
        steps = SAMPLERS_MAP[c.sampler_name].total_steps(c.steps)
        steps = (steps,) if first_steps is None else (first_steps, steps)
        cond, uncond, encode_info = self._encode(prompts, negative_prompts, c, run.settings, *steps)
        return cond, uncond, {**info, **(threshold_params(c.dynamic_thresholding) if c.dynamic_thresholding else {}), **encode_info}

    def _sample(self, run: _Run, config: GenerationConfig, cond, uncond, rng: ImageRNG, start=None, strength=None, fixed_steps=False,
                prefix="", blend=None):
        """start, strength: for img2img, the latent and the denoising strength. Returns (latents, entries for the PNG text).
        After an interrupt the latents are the last preview."""
        c, settings, record, monitor = config, run.settings, run.record, run.monitor
        sampler = SAMPLERS_MAP[c.sampler_name]
        schedule = DiscreteSchedule(model_alphas_cumprod(settings, self.model.ztsnr, self.device), settings.enable_quantization)
        steps = (c.steps, c.steps) if start is None else img2img_steps(c.steps, strength, fixed_steps)
        sigmas = get_sigmas(schedule, sampler, c.scheduler, steps[0], settings)
        record(prefix + "sigmas", sigmas)
        runner = UNetRunner(self.model.unet)

        def unet(x, t, model_cond):
            out = runner(x, t, model_cond)
            record(prefix + "unet", {"x": x, "t": t, "out": out})
            return out

        denoiser = CFGDenoiser(ModelDenoiser(unet, schedule, self.model.v_prediction), cond, uncond, c.cfg_scale,
                               settings, sampler.total_steps(steps[1]), run.empty_prompt, blend, c.dynamic_thresholding)
        last = start

        def guided(x, sigma):
            nonlocal last
            if denoiser.last_cond is not None:
                last = denoiser.last_cond
            elif last is None:
                last = x
            if monitor.interrupted():
                raise _Interrupted
            return denoiser(x, sigma)

        def step(i, x, denoised):
            monitor.step(i, denoiser.last_cond)

        monitor.pass_started(steps[1])
        try:
            if start is None:
                latents = sample(guided, rng, sigmas, sampler, settings, step)
            else:
                noise = rng.next()
                if not prefix and settings.initial_noise_multiplier != 1.0:
                    noise *= settings.initial_noise_multiplier
                latents = sample_img2img(guided, start, noise, rng, sigmas, steps, sampler, settings, step)
        except _Interrupted:
            latents = last
        record(prefix + "latent", latents)
        if torch.isnan(latents[0, 0, 0, 0]):
            raise GenerationError("The UNet produced NaN.")
        return latents, {**sampling_params(c, settings, schedule, start is not None), **denoiser.infotext}

    def _hires(self, run: _Run, config: GenerationConfig, prompts: Prompts, latents, seeds, new_rng):
        """The second pass. Returns (latents, entries for the PNG text)."""
        h, c = config.hires, second_pass(config)
        settings, interrupted = run.settings, run.monitor.interrupted
        width, height, cut_x, cut_y = hires_size(config.width, config.height, h)
        mode = LATENT_MODES.get("Latent" if h.upscaler is None else h.upscaler)
        if mode:
            start = torch.nn.functional.interpolate(latents, size=(height // 8, width // 8), **mode)
        else:
            # A1111 uses the global generator, which then holds the seed of the last image of the batch
            generator = torch.Generator().manual_seed(int(seeds[-1]))
            images = [resize_image(0, image, width, height, settings, self.upscalers, h.upscaler, interrupted, generator)
                      for image in to_images(self.decode(latents))]
            run.record("hires_images", images)
            images = np.array([np.moveaxis(np.array(image).astype(np.float32) / 255.0, 2, 0) for image in images])
            start = self.encode(torch.from_numpy(images), generator)
        start = start[:, :, cut_y // 2:start.shape[2] - (cut_y + 1) // 2, cut_x // 2:start.shape[3] - (cut_x + 1) // 2]
        run.record("hires_start", start)
        run.monitor.pass_done()
        if interrupted():
            return start, {}

        first_steps = SAMPLERS_MAP[config.sampler_name].total_steps(config.steps)
        cond, uncond, info = self._prompts(run, c, prompts.hires_prompt, prompts.hires_negative_prompt, first_steps)
        latents, sampling_info = self._sample(run, c, cond, uncond, new_rng(start.shape[1:]), start, h.denoising_strength, True, "hires_")
        return latents, {**info, **sampling_info}

    def _img2img(self, run: _Run, config: GenerationConfig, prepared: Prepared, cond, uncond, rng: ImageRNG, first_seeds):
        """Returns (latents, entries for the PNG text).

        A1111 takes the noise of the VAE encoder from the global generator, so its result depends on what ran before.
        Here it is seeded for each image. That is what A1111 gives when it runs the same request twice."""
        i, settings = config.img2img, run.settings
        start = torch.cat([self.encode(image[None], torch.Generator().manual_seed(int(seed)))
                           for image, seed in zip(prepared.images, rng.seeds)])
        if i.resize_mode == 3:
            start = torch.nn.functional.interpolate(start, size=(config.height // 8, config.width // 8), mode="bilinear")
        blend = None
        if prepared.mask is not None:
            keep, change = latent_mask(prepared.mask, start, i.mask_round, self.dtype)
            if i.inpainting_fill == 2:  # the same noise in every batch
                start = start * keep + ImageRNG(start.shape[1:], first_seeds, settings, self.device).next() * change
            elif i.inpainting_fill == 3:
                start = start * keep

            def blend(latents):
                return latents * change + start * keep

        run.record("start", start)
        latents, info = self._sample(run, config, cond, uncond, rng, start, i.denoising_strength, settings.img2img_fix_steps, blend=blend)
        if settings.initial_noise_multiplier != 1.0:
            info = {"Noise multiplier": settings.initial_noise_multiplier, **info}
        return blend(latents) if blend else latents, info

    # --- requests ---------------------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, config: GenerationConfig, settings: EngineSettings = EngineSettings(),
                monitor: Monitor = Monitor(), record: Callable = _nothing, use_loras: bool = True) -> Result:
        """record(name, value) gets every stage of every batch. After an interrupt the result holds the
        images finished so far and the last preview of the current batch. Its seeds are those of the whole
        request. use_loras=False removes the LoRA tags from the prompt and does nothing else with them."""
        check_config(config)
        try:
            if config.ultimate:
                return self._ultimate(config, settings, monitor, use_loras)
            return self._generate(config, settings, monitor, record, use_loras)
        except (UpscaleError, WildcardError) as error:
            raise GenerationError(str(error)) from error

    txt2img = generate

    def _ultimate(self, c: GenerationConfig, settings, monitor, use_loras) -> Result:
        """One image after the redraw. If seams are fixed, a second one after that."""
        u = c.ultimate
        if u.upscaler not in self.upscalers.items:
            raise GenerationError(f"could not find upscaler named {u.upscaler}")
        seed, subseed = (random.randrange(4294967294) if s == -1 else int(s) for s in (c.seed, c.subseed))
        c = replace(c, seed=seed, subseed=subseed)
        result = Result(seeds=[seed], subseeds=[subseed], extra=ultimate_params(u))
        if u.seams_fix_type == 1 and u.seams_fix_width + 2 * u.seams_fix_padding < 256:
            result.warnings.append("The band pass is very narrow for SDXL and can leave a damaged strip. Use width 128 and padding 128, or a half tile offset pass.")

        def generate(tile):
            found = self._generate(tile, settings, monitor, _nothing, use_loras)
            result.extra.update(found.extra)
            result.warnings += [x for x in found.warnings if x not in result.warnings]
            return found.images[0] if found.images else None

        used = self._replace_wildcards(c, settings, [seed], result.warnings)
        image = flatten(c.img2img.images[0], settings.img2img_background_color)
        size = target_size(c, image)
        image = enlarge(image, size, u.upscaler, settings, self.upscalers, monitor.interrupted)
        passes = [(redraw_tiles(u, size) if u.redraw_mode != NO_REDRAW else (), u.mask_blur, c.img2img.denoising_strength)]
        if u.seams_fix_type != NO_FIX:
            passes.append((seam_tiles(u, size), 0 if u.seams_fix_type == 1 else u.seams_fix_mask_blur, u.seams_fix_denoise))
        for tiles, blur, strength in passes:
            image = run_tiles(image, c, tiles, blur, strength, generate, monitor.interrupted).copy()
            text = create_infotext(replace(c, width=size[0], height=size[1]), settings, used.prompt[0], used.negative_prompt[0], seed, subseed,
                                   self.model.path.stem if self.model.path else None, self.model_hash, result.extra)
            image.info = {"parameters": text}
            result.images.append(image)
            result.infotexts.append(text)
        result.seeds, result.subseeds, result.prompts, result.negative_prompts = (
            [x] * len(result.images) for x in (seed, subseed, used.prompt[0], used.negative_prompt[0]))
        return result

    def _generate(self, c: GenerationConfig, settings, monitor, record, use_loras) -> Result:
        if c.hires and c.hires.upscaler not in (None, *LATENT_MODES, *self.upscalers.items):
            raise GenerationError(f"could not find upscaler named {c.hires.upscaler}")
        if c.img2img and settings.upscaler_for_img2img not in (None, *self.upscalers.items):
            raise GenerationError(f"could not find upscaler named {settings.upscaler_for_img2img}")
        seed, subseed = (random.randrange(4294967294) if s == -1 else int(s) for s in (c.seed, c.subseed))
        # with a variation, all images share the seed and differ in the variation seed
        total = range(c.batch_size * c.n_iter)
        result = Result(seeds=[seed + (i if c.subseed_strength == 0 else 0) for i in total], subseeds=[subseed + i for i in total])

        every = self._replace_wildcards(c, settings, result.seeds, result.warnings)
        result.prompts, result.negative_prompts = every.prompt, every.negative_prompt

        with tf32():
            run = _Run(settings, monitor, record, use_loras, self._get_empty_prompt(settings), result.warnings)
            prepared = None
            if c.img2img:
                prepared = prepare(c, settings, self.upscalers, monitor.interrupted)
                run.warn(prepared.warnings)
                c = replace(c, batch_size=len(prepared.images))  # with fewer images than batch_size
            for n in range(c.n_iter):
                if monitor.interrupted():
                    break
                batch = slice(n * c.batch_size, (n + 1) * c.batch_size)
                seeds, subseeds = result.seeds[batch], result.subseeds[batch]
                prompts = every.batch(batch)

                def new_rng(shape=(4, c.height // 8, c.width // 8)):
                    return ImageRNG(shape, seeds, settings, self.device, subseeds, c.subseed_strength,
                                    c.seed_resize_from_h, c.seed_resize_from_w)

                if record is not _nothing:
                    record("noise", new_rng().next())

                info = hires_params(c) if c.hires else {}
                cond, uncond, prompt_info = self._prompts(run, c, prompts.prompt, prompts.negative_prompt)
                record("cond", cond)
                record("uncond", uncond)
                if prepared:
                    info = {"Denoising strength": number(c.img2img.denoising_strength), **prepared.infotext}
                    latents, sampling_info = self._img2img(run, c, prepared, cond, uncond, new_rng(), result.seeds[:c.batch_size])
                else:
                    latents, sampling_info = self._sample(run, c, cond, uncond, new_rng())
                info = {**every.infotext, **info, **prompt_info, **model_params(settings, self.model.ztsnr), **sampling_info}

                if c.hires and not monitor.interrupted():
                    latents, more = self._hires(run, c, prompts, latents, seeds, new_rng)
                    info = add_second_pass(info, more)

                images = to_images(self.decode(latents))
                if prepared and prepared.overlays and settings.overlay_inpaint:
                    images = [apply_overlay(image, prepared.paste_to, overlay, settings, self.upscalers)
                              for image, overlay in zip(images, prepared.overlays)]
                monitor.pass_done()
                record("images", images)

                name = self.model.path.stem if self.model.path else None
                for i, image in enumerate(images):
                    text = create_infotext(c, settings, prompts.prompt[i], prompts.negative_prompt[i], seeds[i], subseeds[i],
                                           name, self.model_hash, {**info, **prompts.infotext_of(i, bool(c.hires))})
                    image.info["parameters"] = text
                    result.images.append(image)
                    result.infotexts.append(text)
                result.extra = {k: v for k, v in {**info, **every.infotext_of(0, bool(c.hires))}.items() if v is not None}
        return result
