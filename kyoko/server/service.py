"""Turns requests into runs of the pipeline. One run at a time.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/api/api.py, processing.py (AGPL-3.0).
"""

from __future__ import annotations

import datetime
import gc
import io
import json
import logging
import threading
from dataclasses import replace
from pathlib import Path

import torch

from kyoko.cli import next_number
from kyoko.config import GenerationConfig, HiresConfig, Img2ImgConfig
from kyoko.engine.infotext import VERSION, parse_infotext
from kyoko.engine.lora import LoraLibrary
from kyoko.engine.pipeline import Pipeline, check_config
from kyoko.engine.schedule import SAMPLERS_MAP, resolve_sampler
from kyoko.engine.ultimate import count_tiles, target_size
from kyoko.engine.upscale import UpscalerLibrary
from kyoko.server.checkpoints import CheckpointInfo, CheckpointList
from kyoko.server.images import FORMATS, decode_picture, image_grid, write_image
from kyoko.server.models import GenerationRequest, Img2ImgRequest, Txt2ImgRequest
from kyoko.server.options import DEFAULTS, FROM_INFOTEXT, Options, cast
from kyoko.server.scripts import THRESHOLD, ULTIMATE, ScriptError, read_threshold, read_ultimate
from kyoko.server.state import State

log = logging.getLogger("kyoko")


class RequestError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


# request field -> entry of the PNG text
FIELDS_FROM_INFOTEXT = {
    "prompt": "Prompt", "negative_prompt": "Negative prompt", "cfg_scale": "CFG scale", "width": "Size-1", "height": "Size-2",
    "batch_size": "Batch size", "denoising_strength": "Denoising strength", "steps": "Steps", "seed": "Seed",
    "subseed": "Variation seed", "subseed_strength": "Variation seed strength",
    # A1111 has these two the wrong way round
    "seed_resize_from_h": "Seed resize from-1", "seed_resize_from_w": "Seed resize from-2",
    "refiner_checkpoint": "Refiner", "refiner_switch_at": "Refiner switch at",
    "hr_scale": "Hires upscale", "hr_upscaler": "Hires upscaler", "hr_second_pass_steps": "Hires steps", "hr_resize_x": "Hires resize-1",
    "hr_resize_y": "Hires resize-2", "hr_checkpoint_name": "Hires checkpoint", "hr_prompt": "Hires prompt",
    "hr_negative_prompt": "Hires negative prompt",
    "mask_blur": "Mask blur", "inpaint_full_res_padding": "Masked area padding",
}
CHOICES_FROM_INFOTEXT = {  # the request has the position in the list
    "inpainting_mask_invert": ("Mask mode", ("Inpaint masked", "Inpaint not masked")),
    "inpainting_fill": ("Masked content", ("fill", "original", "latent noise", "latent nothing")),
    "inpaint_full_res": ("Inpaint area", ("Whole picture", "Only masked")),
}
# A1111 does not take the others from the text in an img2img request
IMG2IMG_FROM_INFOTEXT = {"steps", "sampler_name", "scheduler", "seed", "subseed", "subseed_strength", "seed_resize_from_w", "seed_resize_from_h",
                         "refiner_checkpoint", "refiner_switch_at"}
SAME = {"hr_checkpoint_name": "Use same checkpoint", "hr_sampler_name": "Use same sampler", "hr_scheduler": "Use same scheduler"}


def options_from_infotext(values: dict, options: Options) -> list[tuple[str, str, object]]:
    """[(label, option, value)] for the options that differ from the current ones."""
    found = [(label, name, cast(name, values[label])) for label, name in FROM_INFOTEXT.items() if values.get(label) is not None]
    return [x for x in found if x[2] != options.data.get(x[1])]


def fields_from_infotext(values: dict) -> dict:
    found = {field: values[label] for field, label in FIELDS_FROM_INFOTEXT.items() if values.get(label) is not None}
    for field, (label, choices) in CHOICES_FROM_INFOTEXT.items():
        if values.get(label) in choices:
            found[field] = choices.index(values[label])
    found["sampler_name"], found["scheduler"] = resolve_sampler(values.get("Sampler"), values.get("Schedule type"))
    sampler, scheduler = resolve_sampler(
        *(values.get(first if values.get(label) in (None, same) else label) for first, label, same in (
            ("Sampler", "Hires sampler", SAME["hr_sampler_name"]), ("Schedule type", "Hires schedule type", SAME["hr_scheduler"]))))
    found["hr_sampler_name"] = sampler if sampler != values.get("Sampler") else SAME["hr_sampler_name"]
    found["hr_scheduler"] = scheduler if scheduler != values.get("Schedule type") else SAME["hr_scheduler"]
    found["enable_hr"] = "Denoising strength" in values and any(
        label in values for label in ("Hires upscale", "Hires upscaler", "Hires resize-1"))
    return found


def apply_infotext(request: GenerationRequest, options: Options):
    """Fills the fields the request does not set."""
    if not request.infotext:
        return
    values = parse_infotext(request.infotext)
    found = fields_from_infotext(values)
    if isinstance(request, Img2ImgRequest):
        found = {k: v for k, v in found.items() if k in IMG2IMG_FROM_INFOTEXT}
    found = type(request)(**{k: v for k, v in found.items() if k not in request.model_fields_set})
    for name in found.model_fields_set:
        setattr(request, name, getattr(found, name))

    overrides = dict(request.override_settings or {})
    for _, name, value in options_from_infotext(values, options):
        overrides.setdefault(name, value)
    request.override_settings = overrides


def check_supported(request: GenerationRequest):
    if isinstance(request, Img2ImgRequest):
        if request.init_images is None:
            raise RequestError(404, "Init image not found")
        if request.latent_mask:
            raise RequestError(501, "latent_mask is not implemented")
    elif request.enable_hr:
        if request.hr_checkpoint_name not in (None, "", SAME["hr_checkpoint_name"]):
            raise RequestError(501, "Hires fix with another checkpoint is not implemented")
    if request.firstpass_image:
        raise RequestError(501, "firstpass_image is not implemented")
    for name in ("restore_faces", "tiling"):
        if getattr(request, name):
            raise RequestError(501, f"{name} is not implemented")
    if request.refiner_checkpoint not in (None, "", "None", "none"):
        raise RequestError(501, "The refiner is not implemented")
    if request.script_name and not (isinstance(request, Img2ImgRequest) and request.script_name.lower() == ULTIMATE.lower()):
        raise RequestError(422, f"Script '{request.script_name}' not found")
    for name in request.alwayson_scripts or {}:
        if name.lower() == ULTIMATE.lower():
            raise RequestError(422, "Cannot have a selectable script in the always on scripts params")
        if name.lower() != THRESHOLD.lower():
            raise RequestError(422, f"always on script {name} not found")


def find_sampler(name: str | None, scheduler: str | None) -> tuple[str, str]:
    sampler, scheduler = resolve_sampler(name, scheduler)
    if sampler not in SAMPLERS_MAP:
        raise RequestError(400, f"Sampler not found: {sampler} is not implemented")
    return sampler, scheduler


def make_img2img(r: dict) -> Img2ImgConfig:
    blur_x, blur_y = (r["mask_blur_x"], r["mask_blur_y"]) if r["mask_blur"] is None else (r["mask_blur"], r["mask_blur"])
    names = ("denoising_strength", "resize_mode", "mask_round", "inpainting_fill", "inpaint_full_res", "inpaint_full_res_padding")
    return Img2ImgConfig(tuple(decode_picture(x) for x in r["init_images"]), mask=decode_picture(r["mask"]) if r["mask"] else None,
                         mask_blur_x=blur_x, mask_blur_y=blur_y, inpainting_mask_invert=bool(r["inpainting_mask_invert"]),
                         **{name: r[name] for name in names})


def make_hires(r: dict) -> HiresConfig | None:
    if not r.get("enable_hr"):
        return None
    sampler, scheduler = (None if r[name] in ("", SAME[name]) else r[name] for name in ("hr_sampler_name", "hr_scheduler"))
    if sampler:
        sampler, found = find_sampler(sampler, scheduler)
        scheduler = scheduler or (found if found != "Automatic" else None)
    strength = 0.75 if r["denoising_strength"] is None else r["denoising_strength"]  # A1111 fails if it is not set
    return HiresConfig(strength, r["hr_scale"], r["hr_resize_x"], r["hr_resize_y"], r["hr_upscaler"], r["hr_second_pass_steps"], sampler,
                       resolve_sampler(None, scheduler, False)[1] if scheduler else None, r["hr_prompt"], r["hr_negative_prompt"])


def make_config(request: GenerationRequest) -> GenerationConfig:
    # null means the default
    r = {name: type(request).model_fields[name].default if value is None else value for name, value in dict(request).items()}
    if r.get("firstphase_width") or r.get("firstphase_height"):  # an old way to set the size of the first pass
        r["width"], r["height"] = r["firstphase_width"], r["firstphase_height"]
    sampler, scheduler = find_sampler(r["sampler_name"] or r["sampler_index"], r["scheduler"])
    chosen = r["scheduler"] or (scheduler if scheduler != "Automatic" else None)
    sampler, scheduler = resolve_sampler(sampler, chosen, convert_automatic=False)
    names = ("prompt", "negative_prompt", "width", "height", "steps", "cfg_scale", "seed", "subseed", "subseed_strength",
             "seed_resize_from_w", "seed_resize_from_h", "batch_size", "n_iter")
    try:
        threshold = read_threshold(r["alwayson_scripts"], parse_infotext(request.infotext) if request.infotext else {})
    except ScriptError as error:
        raise RequestError(422, str(error)) from None
    return GenerationConfig(sampler_name=sampler, scheduler=scheduler, hires=make_hires(r), dynamic_thresholding=threshold,
                            img2img=make_img2img(r) if isinstance(request, Img2ImgRequest) else None, **{name: r[name] for name in names})


def make_settings(request: GenerationRequest, options: Options):
    changes = {}
    if request.eta is not None:
        changes["eta_ancestral"] = request.eta
    if request.s_min_uncond is not None:
        changes["s_min_uncond"] = request.s_min_uncond
    if isinstance(request, Img2ImgRequest) and request.initial_noise_multiplier is not None:
        changes["initial_noise_multiplier"] = request.initial_noise_multiplier
    for name in ("s_churn", "s_tmin", "s_tmax", "s_noise"):
        # in A1111 an option that is not the default wins over the request
        value = getattr(request, name)
        if value is not None and options[name] == DEFAULTS[name]:
            changes[name] = 0.0 if value == float("inf") else value
    return options.engine_settings(**changes)


class Service:
    def __init__(self, checkpoints: CheckpointList, loras: LoraLibrary | None, options: Options, out: str | Path,
                 embeddings: str | Path | None = None, device="cuda", wildcards: str | Path | None = None,
                 upscalers: UpscalerLibrary | None = None):
        self.checkpoints = checkpoints
        self.loras = loras
        self.options = options
        self.out = Path(out)
        self.embeddings = embeddings
        self.wildcards = Path(wildcards) if wildcards else None  # for the tag completion
        self.device = device
        self.upscalers = upscalers or UpscalerLibrary(device=device)
        self.state = State()
        self.lock = threading.Lock()  # for the pipeline
        self.options_lock = threading.Lock()
        self.pipeline: Pipeline | None = None
        self.loaded: Path | None = None

    # --- checkpoint -------------------------------------------------------------------------------

    def selected_checkpoint(self, options: Options) -> CheckpointInfo:
        found = self.checkpoints.closest(options["sd_model_checkpoint"]) or next(iter(self.checkpoints.items), None)
        if found is None:
            raise RequestError(500, "No SDXL checkpoint found")
        return found

    def load(self, info: CheckpointInfo) -> Pipeline:
        """The lock must be held."""
        if self.pipeline is None or self.loaded != info.path:
            self.pipeline = self.loaded = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log.info("Loading %s", info.name)
            self.pipeline = Pipeline.load(info.path, self.device, self.checkpoints.hash_cache, loras=self.loras, embeddings=self.embeddings,
                                          upscalers=self.upscalers)
            self.loaded = info.path
            self.checkpoints.update_hashes()
        return self.pipeline

    def load_selected(self):
        """At the start. The option then names the loaded checkpoint, as in A1111."""
        info = self.selected_checkpoint(self.options)
        with self.lock:
            self.load(info)
        self.options.data["sd_model_checkpoint"] = self.checkpoints.title_of(info.path)

    def set_options(self, values: dict):
        name = values.get("sd_model_checkpoint")
        if name is not None and self.checkpoints.find(name) is None:
            raise RuntimeError(f"model {name!r} not found")
        if name is not None:
            info = self.checkpoints.find(name)
            with self.lock:
                self.load(info)
            values = {**values, "sd_model_checkpoint": self.checkpoints.title_of(info.path)}
        with self.options_lock:  # a running generation has its own copy
            self.options.update(values)
            self.options.save()

    # --- txt2img and img2img ----------------------------------------------------------------------

    def txt2img(self, request: Txt2ImgRequest):
        return self._run("txt2img", request)

    def img2img(self, request: Img2ImgRequest):
        return self._run("img2img", request)

    def _run(self, kind: str, request: GenerationRequest):
        """Returns (images, info as JSON text, options of this run)."""
        apply_infotext(request, self.options)
        check_supported(request)
        config, save_steps = make_config(request), ()
        if request.script_name:
            try:
                ultimate, *save_steps = read_ultimate(request.script_args, list(self.upscalers.items))
            except ScriptError as error:
                raise RequestError(422, str(error)) from None
            # only the first image, as in the original
            config = replace(config, ultimate=ultimate, batch_size=1, n_iter=1, img2img=replace(config.img2img, images=config.img2img.images[:1], mask=None))
        check_config(config)
        batch_size = config.batch_size  # with fewer start images than this, as many as there are
        if config.img2img and len(config.img2img.images) > 1:
            batch_size = len(config.img2img.images)

        with self.lock:
            options = self.options.copy()
            overrides = dict(request.override_settings or {})
            if self.checkpoints.find(overrides.get("sd_model_checkpoint")) is None:
                overrides.pop("sd_model_checkpoint", None)  # as A1111: an unknown name is ignored
            options.update(overrides)
            if request.override_settings_restore_afterwards is False:
                with self.options_lock:
                    self.options.update(overrides)
            settings = make_settings(request, options)

            jobs = config.n_iter * (2 if config.hires else 1)
            if config.ultimate:
                jobs = count_tiles(config.ultimate, target_size(config, config.img2img.images[0])) or 1
            self.state.begin(f"scripts_{kind}", jobs, config.steps)
            try:
                if options["samples_format"].lower() not in FORMATS:
                    raise RequestError(500, "Invalid image format")
                pipeline = self.load(self.selected_checkpoint(options))
                result = pipeline.generate(config, settings, self.state, use_loras=not request.disable_extra_networks)
                timestamp = self.state.job_timestamp
            finally:
                self.state.end()

            warnings = result.warnings + options.unsupported()
            if request.styles:
                warnings.append("styles are not implemented")
            for warning in warnings:
                log.warning(warning)

            if request.save_images and result.infotexts:  # read by the page when the prompt is empty
                self.out.mkdir(parents=True, exist_ok=True)
                (self.out / "params.txt").write_text(result.infotexts[0], encoding="utf-8")
            images, infotexts, first = list(result.images), list(result.infotexts), 0
            save = bool(request.save_images) and not config.ultimate
            chosen = [x for x, wanted in zip(zip(result.images, result.seeds), save_steps) if wanted]
            if chosen:  # the script saves on its own, also if save_images is off
                self._save(f"{kind}-images", *zip(*chosen), options)
            if save and options["samples_save"]:
                self._save(f"{kind}-images", result.images, result.seeds, options)
            if save and (options["return_grid"] or options["grid_save"]) and (len(images) > 1 or images and not options["grid_only_if_multiple"]):
                grid = image_grid(images, batch_size, options)
                grid.info["parameters"] = infotexts[0]
                if options["grid_save"]:
                    self._save(f"{kind}-grids", [grid], ["grid"], options)
                if options["return_grid"]:
                    images.insert(0, grid)
                    infotexts.insert(0, infotexts[0])
                    first = 1

        count = len(result.seeds) if config.ultimate else config.batch_size * config.n_iter
        width, height = result.images[0].size if config.ultimate else (config.width, config.height)
        info = {
            "prompt": config.prompt, "all_prompts": [config.prompt] * count,
            "negative_prompt": config.negative_prompt,
            "all_negative_prompts": [config.negative_prompt] * count,
            "seed": result.seeds[0], "all_seeds": result.seeds, "subseed": result.subseeds[0], "all_subseeds": result.subseeds,
            "subseed_strength": config.subseed_strength, "width": width, "height": height,
            "sampler_name": config.sampler_name, "cfg_scale": config.cfg_scale, "steps": config.steps,
            "batch_size": batch_size, "restore_faces": False, "face_restoration_model": None,
            "sd_model_name": pipeline.model.path.stem, "sd_model_hash": pipeline.model_hash, "sd_vae_name": None, "sd_vae_hash": None,
            "seed_resize_from_w": config.seed_resize_from_w, "seed_resize_from_h": config.seed_resize_from_h,
            "denoising_strength": request.denoising_strength, "extra_generation_params": result.extra, "index_of_first_image": first,
            "infotexts": infotexts, "styles": request.styles or [], "job_timestamp": timestamp,
            "clip_skip": settings.CLIP_stop_at_last_layers, "is_using_inpainting_conditioning": False, "version": VERSION,
            "warnings": warnings,  # not in A1111
        }
        return images, json.dumps(info), options

    def _save(self, kind: str, images, names, options):
        folder = self.out / kind / datetime.date.today().isoformat()
        folder.mkdir(parents=True, exist_ok=True)
        number = next_number(folder)
        for i, (image, name) in enumerate(zip(images, names)):
            data = io.BytesIO()
            write_image(image, data, options)  # first: it refuses an unknown format
            (folder / f"{number + i:05}-{name}.{options['samples_format'].lower()}").write_bytes(data.getvalue())
