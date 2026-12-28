"""The `parameters` text of a PNG, in the A1111 format.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/processing.py, infotext_utils.py, images.py,
sd_samplers_kdiffusion.py, sd_samplers_common.py, sd_models.py (AGPL-3.0).
"""

from __future__ import annotations

import json
import math
import re

from PIL import PngImagePlugin

from kyoko import __version__
from kyoko.config import EngineSettings, GenerationConfig
from kyoko.engine.samplers import OPTIONS
from kyoko.engine.schedule import SAMPLERS, SAMPLERS_MAP, SCHEDULERS_MAP, DiscreteSchedule
from kyoko.prompt import parser

# Must not look like an A1111 version. A1111 turns on old behaviour for versions below 1.8.
VERSION = f"kyoko-{__version__}"


def quote(value):
    text = str(value)
    if "," not in text and "\n" not in text and ":" not in text:
        return value
    return json.dumps(value, ensure_ascii=False)


def number(value):
    """2.0 -> 2, as the page of A1111 sends it."""
    return int(value) if value == int(value) else value


def model_params(settings: EngineSettings, ztsnr: bool) -> dict:
    result = {}
    if settings.use_downcasted_alpha_bar:
        result["Downcast alphas_cumprod"] = True
    if settings.sd_noise_schedule == "Zero Terminal SNR" or ztsnr:
        result["Noise Schedule"] = settings.sd_noise_schedule
    return result


def sampling_params(config: GenerationConfig, settings: EngineSettings, model: DiscreteSchedule, img2img=False) -> dict:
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

    if img2img and s.img2img_extra_noise > 0:
        result["Extra noise"] = s.img2img_extra_noise
    if s.sgm_noise_multiplier and not img2img:
        result["SGM noise multiplier"] = True
    options = OPTIONS[sampler.function]
    for option, label, default in (("eta", "Eta", 1.0), ("s_churn", "Sigma churn", 0.0), ("s_tmin", "Sigma tmin", 0.0),
                                   ("s_tmax", "Sigma tmax", 0.0), ("s_noise", "Sigma noise", 1.0)):
        value = s.eta_ancestral if option == "eta" else getattr(s, option)
        if option in options and value != default:
            result[label] = value
    return result


def hires_params(config: GenerationConfig) -> dict:
    """What Hires fix adds. The schedule type is known later and comes from sampling_params()."""
    c, h = config, config.hires
    return {
        "Denoising strength": number(h.denoising_strength),
        "Hires sampler": h.sampler_name if h.sampler_name not in (None, c.sampler_name) else None,
        "Hires prompt": h.prompt if h.prompt not in ("", c.prompt) else None,
        "Hires negative prompt": h.negative_prompt if h.negative_prompt not in ("", c.negative_prompt) else None,
        "Hires schedule type": None,
        **({"Hires resize": f"{h.resize_x}x{h.resize_y}"} if h.resize_x or h.resize_y else {"Hires upscale": number(h.scale)}),
        **({"Hires steps": h.steps} if h.steps else {}),
        **({"Hires upscaler": h.upscaler} if h.upscaler is not None else {}),
    }


def create_infotext(config: GenerationConfig, settings: EngineSettings, prompt: str, negative_prompt: str, seed: int,
                    subseed: int, model_name: str | None = None, model_hash: str | None = None,
                    extra: dict | None = None) -> str:
    """prompt: with its <lora:...> tags."""
    c, s = config, settings
    uses_ensd = (s.eta_noise_seed_delta != 0 and s.eta_ancestral != 0
                 and SAMPLERS_MAP[c.sampler_name].options.get("uses_ensd", False))
    resize = c.seed_resize_from_w > 0 and c.seed_resize_from_h > 0
    params = {
        "Steps": c.steps,
        "Sampler": c.sampler_name,
        "Schedule type": c.scheduler,
        "CFG scale": number(c.cfg_scale),
        "Seed": seed,
        "Size": f"{c.width}x{c.height}",
        "Model hash": model_hash,
        "Model": model_name,
        "Variation seed": subseed if c.subseed_strength != 0 else None,
        "Variation seed strength": c.subseed_strength if c.subseed_strength != 0 else None,
        "Seed resize from": f"{c.seed_resize_from_w}x{c.seed_resize_from_h}" if resize else None,
        "Denoising strength": (extra or {}).get("Denoising strength"),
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


# --- reading --------------------------------------------------------------------------------------

PARAM = re.compile(r'\s*(\w[\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)')
IMAGE_SIZE = re.compile(r"^(\d+)x(\d+)$")
IGNORED_IMAGE_INFO = {
    "jfif", "jfif_version", "jfif_unit", "jfif_density", "dpi", "exif", "loop", "background", "timestamp", "duration",
    "progressive", "progression", "icc_profile", "chromaticity", "photoshop",
}
DEFAULTS = {  # what a missing entry means
    "Clip skip": "1", "Hires resize-1": 0, "Hires resize-2": 0, "Hires sampler": "Use same sampler",
    "Hires schedule type": "Use same scheduler", "Hires checkpoint": "Use same checkpoint", "Hires prompt": "",
    "Hires negative prompt": "", "Mask mode": "Inpaint masked", "Masked content": "original",
    "Inpaint area": "Whole picture", "Masked area padding": 32,
}
LATER_DEFAULTS = {
    "RNG": "GPU", "Schedule type": "Automatic", "Schedule max sigma": 0, "Schedule min sigma": 0, "Schedule rho": 0,
    "VAE Encoder": "Full", "VAE Decoder": "Full", "FP8 weight": "Disable",
}


def unquote(text):
    if len(text) == 0 or text[0] != '"' or text[-1] != '"':
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


def _version(text) -> tuple | None:
    """v1.7.0-225-gabcdef12 gives (1, 7, 0, 225). None if it is not an A1111 version."""
    found = re.match(r"v?(\d+)\.(\d+)(?:\.(\d+))?(-RC)?(?:-(\d+))?(?:-.*)?$", text or "")
    if not found:
        return None
    major, minor, patch, candidate, commits = found.groups()
    return int(major), int(minor), int(patch or 0), -1 if candidate else int(commits or 0)


def _old_versions(values: dict):
    """Turns on the behaviour of the A1111 version that wrote the text."""
    version = _version(values.get("Version"))
    if version is None:
        return
    if version < (1, 6, 0, 0) and "[" in values.get("Prompt", ""):
        values["Old prompt editing timelines"] = True
    if version < (1, 6, 0, 0) and values.get("Sampler", "") in ("DDIM", "PLMS"):
        values["Pad conds v0"] = True
    if version < (1, 7, 0, 225):
        values["Downcast alphas_cumprod"] = True
    if version < (1, 8, 0, 0) and values.get("Refiner"):
        values["Refiner switch by sampling steps"] = True


def _old_hires_size(values: dict):
    width, height = values.get("First pass size-1"), values.get("First pass size-2")
    if width is None or height is None:
        return
    width, height = int(width), int(height)
    full_width, full_height = int(values.get("Size-1", 512)), int(values.get("Size-2", 512))
    if width == 0 or height == 0:
        scale = math.sqrt(512 * 512 / (full_width * full_height))
        width, height = (math.ceil(scale * x / 64) * 64 for x in (full_width, full_height))
    values["Size-1"], values["Size-2"] = width, height
    values["Hires resize-1"], values["Hires resize-2"] = full_width, full_height


def split_infotext(text: str) -> tuple[str, str, str]:
    """(prompt, negative prompt, line with the settings)"""
    prompt, negative_prompt, in_negative = "", "", False
    *lines, last = text.strip().split("\n")
    if len(PARAM.findall(last)) < 3:
        lines.append(last)
        last = ""
    for line in lines:
        line = line.strip()
        if line.startswith("Negative prompt:"):
            in_negative = True
            line = line[16:].strip()
        if in_negative:
            negative_prompt += ("" if negative_prompt == "" else "\n") + line
        else:
            prompt += ("" if prompt == "" else "\n") + line
    return prompt, negative_prompt, last


def list_parameters(settings: str) -> list[tuple[str, str]]:
    """The settings as written, without defaults. What is not "name: value" comes last, so nothing is lost."""
    found = [(key, value) for key, value in ((k, str(unquote(v))) for k, v in PARAM.findall(settings)) if value]
    rest = PARAM.sub("", settings).strip(" ,")
    return found + ([("Other", rest)] if rest else [])


def parse_infotext(text: str) -> dict:
    """A1111's names. A size becomes two entries, Size-1 and Size-2. Values stay text."""
    prompt, negative_prompt, last = split_infotext(text)
    result = {}
    for key, value in PARAM.findall(last):
        if not value:
            continue
        if value[0] == '"' and value[-1] == '"':
            value = unquote(value)
        size = IMAGE_SIZE.match(value) if isinstance(value, str) else None
        if size:
            result[f"{key}-1"], result[f"{key}-2"] = size[1], size[2]
        else:
            result[key] = value

    result["Prompt"], result["Negative prompt"] = prompt, negative_prompt
    if result.get("Hypernet") is not None:
        result["Prompt"] += f"<hypernet:{result['Hypernet']}:{result.get('Hypernet strength', '1.0')}>"
    if "Hires resize-1" not in result:
        result["Hires resize-1"] = result["Hires resize-2"] = 0
    for key, value in DEFAULTS.items():
        result.setdefault(key, value)
    _old_hires_size(result)
    for key, value in LATER_DEFAULTS.items():
        result.setdefault(key, value)
    if result["FP8 weight"] != "Disable":
        result.setdefault("Cache FP16 weight for LoRA", False)

    weights = parser.parse_prompt_attention(prompt) + parser.parse_prompt_attention(negative_prompt)
    if any(weight != 1.0 and part != "BREAK" for part, weight in weights):
        result.setdefault("Emphasis", "Original")
    result.setdefault("Refiner switch by sampling steps", False)
    _old_versions(result)
    return result


USER_COMMENT, EXIF_IFD = 0x9286, 0x8769


def _read_user_comment(data) -> str:
    if not isinstance(data, bytes):
        return str(data or "")
    if data.startswith(b"UNICODE\0"):
        return data[8:].decode("utf_16_be", errors="ignore")
    if data.startswith(b"ASCII\0\0\0"):
        return data[8:].decode("ascii", errors="ignore")
    return data.decode("utf8", errors="ignore")


def exif_with(infotext: str):
    """For JPEG and WebP, where A1111 stores the text in the EXIF user comment."""
    from PIL import Image

    exif = Image.Exif()
    exif.get_ifd(EXIF_IFD)[USER_COMMENT] = b"UNICODE\0" + infotext.encode("utf_16_be")
    return exif


def read_infotext(image) -> tuple[str | None, dict]:
    """Returns (generation text, other entries)."""
    items = dict(image.info or {})
    text = items.pop("parameters", None)
    if "exif" in items:
        comment = _read_user_comment(image.getexif().get_ifd(EXIF_IFD).get(USER_COMMENT, b""))
        text = comment or text
    elif "comment" in items:
        text = items["comment"].decode("utf8", errors="ignore") if isinstance(items["comment"], bytes) else items["comment"]
    items = {key: value for key, value in items.items() if key not in IGNORED_IMAGE_INFO}

    if items.get("Software") == "NovelAI":
        try:
            info = json.loads(items["Comment"])
            names = {name: s.label for s in SAMPLERS for name in (*s.aliases, s.label.lower())}
            text = (f"{items['Description']}\nNegative prompt: {info['uc']}\nSteps: {info['steps']}, "
                    f"Sampler: {names.get(info['sampler'], 'Euler a')}, CFG scale: {info['scale']}, Seed: {info['seed']}, "
                    f"Size: {image.width}x{image.height}, Clip skip: 2, ENSD: 31337")
        except (KeyError, ValueError):
            pass
    return text, items
