"""The `parameters` text of a PNG, in the A1111 format.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/processing.py, infotext_utils.py, images.py,
sd_samplers_kdiffusion.py, sd_samplers_common.py, sd_models.py (AGPL-3.0).
"""

from __future__ import annotations

import json

from PIL import PngImagePlugin

from kyoko import __version__
from kyoko.config import EngineSettings, GenerationConfig
from kyoko.engine.samplers import OPTIONS
from kyoko.engine.schedule import SAMPLERS_MAP, SCHEDULERS_MAP, DiscreteSchedule

# Must not look like an A1111 version. A1111 turns on old behaviour for versions below 1.8.
VERSION = f"kyoko-{__version__}"


def quote(value):
    text = str(value)
    if "," not in text and "\n" not in text and ":" not in text:
        return value
    return json.dumps(value, ensure_ascii=False)


def model_params(settings: EngineSettings, ztsnr: bool) -> dict:
    result = {}
    if settings.use_downcasted_alpha_bar:
        result["Downcast alphas_cumprod"] = True
    if settings.sd_noise_schedule == "Zero Terminal SNR" or ztsnr:
        result["Noise Schedule"] = settings.sd_noise_schedule
    return result


def sampling_params(config: GenerationConfig, settings: EngineSettings, model: DiscreteSchedule) -> dict:
    """What the sampler adds: only values that are not the default."""
    s = settings
    sampler = SAMPLERS_MAP[config.sampler_name]
    result = {}
    if s.always_discard_next_to_last_sigma and not sampler.options.get("discard_next_to_last_sigma"):
        result["Discard penultimate sigma"] = True

    name = config.scheduler or "Automatic"
    scheduler = SCHEDULERS_MAP.get(sampler.options.get("scheduler") if name == "Automatic" else name)
    if scheduler is not None and scheduler.function is not None:
        result["Schedule type"] = scheduler.label
        if s.sigma_min not in (0, model.sigmas[0].item()):
            result["Schedule min sigma"] = s.sigma_min
        if s.sigma_max not in (0, model.sigmas[-1].item()):
            result["Schedule max sigma"] = s.sigma_max
        if scheduler.default_rho != -1 and s.rho not in (0, scheduler.default_rho):
            result["Schedule rho"] = s.rho
        if scheduler.label == "Beta":
            result["Beta schedule alpha"], result["Beta schedule beta"] = s.beta_dist_alpha, s.beta_dist_beta

    if s.sgm_noise_multiplier:
        result["SGM noise multiplier"] = True
    options = OPTIONS[sampler.function]
    for option, label, default in (("eta", "Eta", 1.0), ("s_churn", "Sigma churn", 0.0), ("s_tmin", "Sigma tmin", 0.0),
                                   ("s_tmax", "Sigma tmax", 0.0), ("s_noise", "Sigma noise", 1.0)):
        value = s.eta_ancestral if option == "eta" else getattr(s, option)
        if option in options and value != default:
            result[label] = value
    return result


def create_infotext(config: GenerationConfig, settings: EngineSettings, prompt: str, negative_prompt: str, seed: int,
                    subseed: int, model_name: str | None = None, model_hash: str | None = None,
                    extra: dict | None = None) -> str:
    """prompt: with its <lora:...> tags."""
    c, s = config, settings
    uses_ensd = (s.eta_noise_seed_delta != 0 and s.eta_ancestral != 0
                 and SAMPLERS_MAP[c.sampler_name].options.get("uses_ensd", False))
    resize = c.seed_resize_from_w > 0 and c.seed_resize_from_h > 0
    cfg = int(c.cfg_scale) if c.cfg_scale == int(c.cfg_scale) else c.cfg_scale
    params = {
        "Steps": c.steps,
        "Sampler": c.sampler_name,
        "Schedule type": c.scheduler,
        "CFG scale": cfg,
        "Seed": seed,
        "Size": f"{c.width}x{c.height}",
        "Model hash": model_hash,
        "Model": model_name,
        "Variation seed": subseed if c.subseed_strength != 0 else None,
        "Variation seed strength": c.subseed_strength if c.subseed_strength != 0 else None,
        "Seed resize from": f"{c.seed_resize_from_w}x{c.seed_resize_from_h}" if resize else None,
        "Clip skip": s.CLIP_stop_at_last_layers if s.CLIP_stop_at_last_layers > 1 else None,
        "ENSD": s.eta_noise_seed_delta if uses_ensd else None,
        "RNG": s.randn_source if s.randn_source != "GPU" else None,
        **(extra or {}),
        "Version": VERSION,
    }
    last = ", ".join(k if k == v else f"{k}: {quote(v)}" for k, v in params.items() if v is not None)
    negative = f"\nNegative prompt: {negative_prompt}" if negative_prompt else ""
    return f"{prompt}{negative}\n{last}".strip()


def save_png(image, path, infotext: str):
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", infotext)
    image.save(path, format="PNG", pnginfo=info)
