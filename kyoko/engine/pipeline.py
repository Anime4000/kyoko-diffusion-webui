"""txt2img: prompts to images.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/processing.py, sd_samplers_common.py,
devices.py (AGPL-3.0).
"""

from __future__ import annotations

import contextlib
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image

from kyoko.config import EngineSettings, GenerationConfig
from kyoko.engine import lora
from kyoko.engine.checkpoint import SDXLModel, load_checkpoint
from kyoko.engine.denoiser import CFGDenoiser, ModelDenoiser, UNetRunner, autocast
from kyoko.engine.hashes import file_sha256
from kyoko.engine.infotext import create_infotext, model_params, sampling_params
from kyoko.engine.rng import ImageRNG
from kyoko.engine.samplers import sample
from kyoko.engine.schedule import SAMPLERS_MAP, SCHEDULERS_MAP, DiscreteSchedule, get_sigmas, model_alphas_cumprod
from kyoko.engine.text import Conditioner, EmbeddingDatabase
from kyoko.engine.vae import SCALE_FACTOR
from kyoko.prompt import parser
from kyoko.prompt.tokenizers import ClipGTokenizer, ClipLTokenizer


class GenerationError(RuntimeError):
    pass


@dataclass
class Result:
    images: list[Image.Image] = field(default_factory=list)
    infotexts: list[str] = field(default_factory=list)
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

    def step(self, i: int, preview: torch.Tensor):
        """preview: denoised latents without guidance."""

    def batch_done(self):
        pass


class _Interrupted(Exception):
    pass


def _nothing(name, value):
    pass


def to_images(decoded: torch.Tensor) -> list[Image.Image]:
    """decoded: -1..1, on the CPU. Truncates, does not round."""
    decoded = torch.clamp((decoded.float() + 1.0) / 2.0, min=0.0, max=1.0)
    return [Image.fromarray((255.0 * np.moveaxis(x.numpy(), 0, 2)).astype(np.uint8)) for x in decoded]


def check_config(config: GenerationConfig):
    if config.sampler_name not in SAMPLERS_MAP:
        raise GenerationError(f"Unknown sampler {config.sampler_name!r}. Available: {', '.join(SAMPLERS_MAP)}")
    if config.scheduler not in SCHEDULERS_MAP:
        labels = dict.fromkeys(s.label for s in SCHEDULERS_MAP.values())
        raise GenerationError(f"Unknown scheduler {config.scheduler!r}. Available: {', '.join(labels)}")
    for name in ("width", "height"):
        value = getattr(config, name)
        if value < 64:  # the image size is rounded down to a multiple of 8, as in A1111
            raise GenerationError(f"{name} is {value}. It must be at least 64.")
    for name in ("steps", "batch_size", "n_iter"):
        if getattr(config, name) < 1:
            raise GenerationError(f"{name} must be at least 1.")


class Pipeline:
    def __init__(self, model: SDXLModel, device="cuda", loras: lora.LoraLibrary | None = None,
                 embeddings: str | Path | None = None, model_hash: str | None = None):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.loras = loras
        self.model_hash = model_hash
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

    def _encode(self, prompts, negative_prompts, config, settings, total_steps):
        """Returns (cond, uncond, entries for the PNG text)."""
        conditioner = self._conditioner(settings)
        size = {"width": config.width, "height": config.height}
        arguments = total_steps, None, settings.use_old_scheduling
        negative = parser.SdConditioning(negative_prompts, is_negative_prompt=True, **size)
        with autocast(self.dtype, self.device):
            uncond = parser.get_learned_conditioning(conditioner, negative, *arguments)
            cond = parser.get_multicond_learned_conditioning(conditioner, parser.SdConditioning(prompts, **size), *arguments)

        info = {}
        if settings.use_old_scheduling:
            old, new = (parser.get_learned_conditioning_prompt_schedules([*prompts, *negative_prompts], total_steps, None, x)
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

    # --- txt2img ----------------------------------------------------------------------------------

    @torch.no_grad()
    def txt2img(self, config: GenerationConfig, settings: EngineSettings = EngineSettings(),
                monitor: Monitor = Monitor(), record: Callable = _nothing, use_loras: bool = True) -> Result:
        """record(name, value) gets every stage of every batch. After an interrupt the result holds the
        images finished so far and the last preview of the current batch. Its seeds are those of the whole
        request. use_loras=False removes the LoRA tags from the prompt and does nothing else with them."""
        check_config(config)
        c, sampler = config, SAMPLERS_MAP[config.sampler_name]
        seed, subseed = (random.randrange(4294967294) if s == -1 else int(s) for s in (c.seed, c.subseed))
        # with a variation, all images share the seed and differ in the variation seed
        total = range(c.batch_size * c.n_iter)
        result = Result(seeds=[seed + (i if c.subseed_strength == 0 else 0) for i in total], subseeds=[subseed + i for i in total])

        with tf32():
            empty_prompt = self._get_empty_prompt(settings)
            for n in range(c.n_iter):
                if monitor.interrupted():
                    break
                batch = slice(n * c.batch_size, (n + 1) * c.batch_size)
                seeds, subseeds = result.seeds[batch], result.subseeds[batch]

                prompts, tags = lora.parse_prompts([c.prompt] * c.batch_size)
                warnings = []
                info = self._apply_loras(tags if use_loras else [], warnings)
                result.warnings += [w for w in warnings if w not in result.warnings]
                total_steps = sampler.total_steps(c.steps)
                cond, uncond, encode_info = self._encode(prompts, [c.negative_prompt] * c.batch_size, c, settings, total_steps)
                record("cond", cond)
                record("uncond", uncond)

                alphas = model_alphas_cumprod(settings, self.model.ztsnr, self.device)
                schedule = DiscreteSchedule(alphas, settings.enable_quantization)
                sigmas = get_sigmas(schedule, sampler, c.scheduler, c.steps, settings)
                record("sigmas", sigmas)

                runner = UNetRunner(self.model.unet)

                def unet(x, t, model_cond):
                    out = runner(x, t, model_cond)
                    record("unet", {"x": x, "t": t, "out": out})
                    return out

                denoiser = CFGDenoiser(ModelDenoiser(unet, schedule, self.model.v_prediction), cond, uncond, c.cfg_scale,
                                       settings, total_steps, empty_prompt)

                last = None

                def guided(x, sigma):
                    nonlocal last
                    last = x if denoiser.last_cond is None else denoiser.last_cond
                    if monitor.interrupted():
                        raise _Interrupted
                    return denoiser(x, sigma)

                def step(i, x, denoised):
                    monitor.step(i, denoiser.last_cond)

                noise = ImageRNG((4, c.height // 8, c.width // 8), seeds, settings, self.device, subseeds,
                                 c.subseed_strength, c.seed_resize_from_h, c.seed_resize_from_w)
                try:
                    latents = sample(guided, noise, sigmas, sampler, settings, step)
                except _Interrupted:
                    latents = last
                record("latent", latents)
                if torch.isnan(latents[0, 0, 0, 0]):
                    raise GenerationError("The UNet produced NaN.")
                images = to_images(self.decode(latents))
                monitor.batch_done()
                record("images", images)

                info = {**info, **encode_info, **model_params(settings, self.model.ztsnr),
                        **sampling_params(c, settings, schedule), **denoiser.infotext}
                name = self.model.path.stem if self.model.path else None
                for i, image in enumerate(images):
                    text = create_infotext(c, settings, c.prompt, c.negative_prompt, seeds[i], subseeds[i], name,
                                           self.model_hash, info)
                    image.info["parameters"] = text
                    result.images.append(image)
                    result.infotexts.append(text)
                result.extra = info
        return result
