"""Upscalers against A1111 and spandrel, and the second pass against A1111's StableDiffusionProcessingTxt2Img."""

import contextlib
import logging
import math
import os
import re
import sys
import types
from collections import namedtuple
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pytest
import torch
import tqdm
from PIL import Image

from conftest import A1111, REFS, randomize
from kyoko.config import EngineSettings, GenerationConfig, HiresConfig
from kyoko.engine import infotext, pipeline, schedule, upscale
from kyoko.engine.pipeline import GenerationError
from kyoko.engine.upscale import UpscaleError, UpscalerLibrary
from test_pipeline import small  # noqa: F401
from test_samplers import a1111_sampler, fake_denoised  # noqa: F401


def picture(width, height, seed=0, mode="RGB"):
    """Smooth colors with noise."""
    generator = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    waves = np.stack([np.sin(x / 9 + i) + np.cos(y / 7 - i) for i in range(3)], axis=2) * 60 + 128
    pixels = np.clip(waves + generator.normal(0, 12, waves.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels).convert(mode)


# --- the network ----------------------------------------------------------------------------------

@pytest.fixture(scope="session")
def spandrel():
    path = REFS / "spandrel/libs/spandrel"
    if not path.exists():
        pytest.skip("Run: python scripts/fetch_refs.py")
    sys.path.insert(0, str(path))
    import spandrel
    return spandrel


def real_esrgan_names(state, blocks):
    names = {"model.0": "conv_first", f"model.1.sub.{blocks}": "conv_body", "model.3": "conv_up1", "model.6": "conv_up2",
             "model.8": "conv_hr", "model.10": "conv_last"}
    result = {}
    for key, value in state.items():
        name, kind = key.rsplit(".", 1)
        block = re.fullmatch(r"model\.1\.sub\.(\d+)\.RDB(\d)\.conv(\d)\.0", name)
        result[f"{names[name] if not block else 'body.{}.rdb{}.conv{}'.format(*block.groups())}.{kind}"] = value
    return result


def bsrgan_names(state, blocks):
    result = {}
    for key, value in real_esrgan_names(state, blocks).items():
        key = re.sub(r"^body\.(\d+)\.rdb", r"RRDB_trunk.\1.RDB", key)
        for new, old in (("conv_body", "trunk_conv"), ("conv_up", "upconv"), ("conv_hr", "HRconv")):
            key = key.replace(new, old)
        result[key] = value
    return result


NETWORKS = {
    "4x": ({}, lambda s, n: s), "2x": ({"scale": 2}, lambda s, n: s), "1x": ({"scale": 1}, lambda s, n: s), "8x": ({"scale": 8}, lambda s, n: s),
    "plus": ({"plus": True}, lambda s, n: s), "real": ({}, lambda s, n: {"params_ema": real_esrgan_names(s, n)}), "bsrgan": ({}, bsrgan_names),
    "shuffle": ({"in_nc": 12, "shuffle_factor": 2}, lambda s, n: {"params_ema": real_esrgan_names(s, n)}),
}


def make_file(folder, kind="4x", name="tiny"):
    options, rename = NETWORKS[kind]
    network = upscale.RRDBNet(num_filters=16, num_blocks=2, **options)
    randomize(network, 3)
    path = folder / f"{name}.pth"
    torch.save(rename(network.state_dict(), 2), path)
    return path


@pytest.mark.parametrize("kind", NETWORKS)
def test_network(spandrel, tmp_path, kind):
    path = make_file(tmp_path, kind)
    theirs = spandrel.ModelLoader(device="cpu").load_from_file(str(path))
    assert theirs.architecture.name == "ESRGAN"
    mine = upscale.load_network(path)
    for size in ((24, 16), (17, 23)):
        x = torch.rand(1, 3, *size, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            a, b = mine(x), theirs.model(x)
        assert a.std() > 1e-3 and torch.equal(a, b)


def test_other_files_are_refused(tmp_path):
    torch.save({"a": torch.zeros(1)}, tmp_path / "a.pth")
    (tmp_path / "b.pth").write_bytes(b"no")
    for name, text in (("a", "not an ESRGAN"), ("b", "cannot be read")):
        with pytest.raises(UpscaleError, match=text):
            upscale.load_network(tmp_path / f"{name}.pth")


# --- images ---------------------------------------------------------------------------------------

@pytest.fixture
def a1111_images(ref, spandrel, tmp_path):
    """images.resize_image() with the upscalers of upscaler.py and one ESRGAN file."""
    make_file(tmp_path)
    ref.reset(upscaler_for_img2img=None, enable_upscale_progressbar=False)
    shared = types.SimpleNamespace(opts=ref.opts, state=types.SimpleNamespace(interrupted=False), device="cpu", models_path="",
                                   cmd_opts=types.SimpleNamespace(no_half=True))
    modules = types.SimpleNamespace(shared=shared)
    images = types.SimpleNamespace(Grid=namedtuple("_Grid", ["tiles", "tile_w", "tile_h", "image_w", "image_h", "overlap"]))
    images.Grid.tile_count = property(lambda self: 1)
    for name in ("split_grid", "combine_grid"):
        setattr(images, name, ref.function("modules/images.py", name, Image=Image, np=np, math=math, Grid=images.Grid))

    file, scope = "modules/upscaler_utils.py", dict(np=np, torch=torch, Image=Image, images=images, shared=shared, tqdm=tqdm,
                                                    logger=logging.getLogger("x"),
                                                    devices=types.SimpleNamespace(without_autocast=contextlib.nullcontext),
                                                    torch_utils=types.SimpleNamespace(get_param=lambda m: next(m.model.parameters())))
    for name in ("pil_image_to_torch_bgr", "torch_bgr_to_pil_image", "upscale_pil_patch", "upscale_with_model"):
        ref.function(file, name, **scope)
        scope[name] = ref.function(file, name, **scope)

    file, common = "modules/upscaler.py", dict(modules=modules, shared=shared, os=os, abstractmethod=lambda f: f, PIL=types.SimpleNamespace(Image=Image),
                                               LANCZOS=Image.LANCZOS, NEAREST=Image.NEAREST)
    base = common["Upscaler"] = ref.function(file, "Upscaler", **common)
    common["UpscalerData"] = ref.function(file, "UpscalerData", **common)
    found = [ref.function(file, name, **common)().scalers[0] for name in ("UpscalerNone", "UpscalerLanczos", "UpscalerNearest")]

    class ESRGAN(base):
        def do_upscale(self, img, path):
            model = spandrel.ModelLoader(device="cpu").load_from_file(path)
            return scope["upscale_with_model"](model, img, tile_size=ref.opts.ESRGAN_tile, tile_overlap=ref.opts.ESRGAN_tile_overlap)

    found.append(common["UpscalerData"]("tiny", str(tmp_path / "tiny.pth"), ESRGAN()))
    shared.sd_upscalers = found
    images.resize_image = ref.function("modules/images.py", "resize_image", opts=ref.opts, shared=shared, Image=Image, LANCZOS=Image.LANCZOS)
    images.library = UpscalerLibrary([tmp_path], "cpu")
    images.upscale_with_model = scope["upscale_with_model"]
    return images


SIZES = [((40, 30), (80, 60)), ((40, 30), (100, 61)), ((40, 30), (31, 90)), ((41, 33), (41, 33)), ((64, 48), (24, 40)), ((30, 20), (200, 130)), ((16, 48), (64, 64))]


@pytest.mark.parametrize("name", [None, "None", "Lanczos", "Nearest", "tiny"])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_resize(ref, a1111_images, mode, name):
    ref.opts.ESRGAN_tile, ref.opts.ESRGAN_tile_overlap = 32, 6
    settings = EngineSettings(ESRGAN_tile=32, ESRGAN_tile_overlap=6)
    for size, (width, height) in SIZES:
        for kind in ("RGB", "L"):
            image = picture(*size, mode=kind)
            mine = upscale.resize_image(mode, image, width, height, settings, a1111_images.library, name)
            theirs = a1111_images.resize_image(mode, image, width, height, upscaler_name=name)
            assert mine.size == (width, height) and mine.mode == theirs.mode
            assert np.array_equal(mine, theirs), (size, width, height, kind)


@pytest.mark.parametrize("tile,overlap", [(0, 0), (32, 8), (48, 1), (192, 8)])
def test_tiles(a1111_images, tile, overlap):
    network = upscale.load_network(a1111_images.library.items["tiny"].path)

    class Descriptor:
        model = network

        def __call__(self, x):
            return network(x)

    for size in ((100, 70), (33, 64), (20, 20)):
        image = picture(*size)
        mine = upscale.upscale_with_network(network, image, tile, overlap)
        theirs = a1111_images.upscale_with_model(Descriptor(), image, tile_size=tile, tile_overlap=overlap)
        assert mine.size == (size[0] * 4, size[1] * 4) and np.array_equal(mine, theirs)


def test_library(tmp_path):
    for name in ("b", "A", "RealESRGAN_x4plus", "RealESRGAN_x4plus_anime_6B", "realesr-general-x4v3"):
        (tmp_path / f"{name}.pth").touch()
    found = UpscalerLibrary([tmp_path], "cpu").items
    assert list(found) == ["None", "Lanczos", "Nearest", "A", "b", "R-ESRGAN 4x+", "R-ESRGAN 4x+ Anime6B"]
    assert [x.half for x in found.values()] == [False] * 5 + [True] * 2


def test_latent_modes(ref):
    source = (A1111 / "modules/shared.py").read_text(encoding="utf-8")
    scope, start = {}, source.index("latent_upscale_default_mode")
    exec(source[start:source.index("\n}", start) + 2], scope)
    assert scope["latent_upscale_modes"] == upscale.LATENT_MODES and scope["latent_upscale_default_mode"] == "Latent"


# --- second pass ----------------------------------------------------------------------------------

@pytest.fixture
def a1111_txt2img(ref, sgm, a1111_images, a1111_sampler, small, monkeypatch):  # noqa: F811
    """run(config, settings) -> (latent, p). The model is fake_denoised(), the VAE is the small one."""
    vae = small.model.vae
    parser = types.SimpleNamespace(
        SdConditioning=ref.prompt_parser.SdConditioning, get_learned_conditioning="uncond", get_multicond_learned_conditioning="cond")

    @dataclass
    class Processing:
        prompt: str = ""
        negative_prompt: str = ""
        width: int = 512
        height: int = 512
        steps: int = 20
        cfg_scale: float = 7.0
        sampler_name: str = "Euler"
        scheduler: str = "Automatic"
        batch_size: int = 1
        n_iter: int = 1
        seed_resize_from_w: int = 0
        seed_resize_from_h: int = 0
        subseed_strength: float = 0
        styles: Any = None
        extra_generation_params: dict = field(default_factory=dict)
        eta = None
        s_min_uncond = 0.0
        sampler_noise_scheduler_override = None
        scripts = None
        is_hr_pass = False
        iteration = 0
        disable_extra_networks = True
        hr_checkpoint_info = None
        firstpass_image = None
        cached_c = cached_uc = None

        def __post_init__(self):
            self.conds = []

        def setup_prompts(self):
            self.all_prompts = [self.prompt] * self.batch_size
            self.all_negative_prompts = [self.negative_prompt] * self.batch_size

        def parse_extra_network_prompts(self):
            pass

        def txt2img_image_conditioning(self, x):
            return None

        def img2img_image_conditioning(self, *args):
            return None

        def get_token_merging_ratio(self, for_hr=False):
            return 0

        def save_samples(self):
            return False

        def get_conds_with_caching(self, function, prompts, steps, caches, networks, hires_steps=None):
            self.conds.append((function, list(prompts), prompts.width, prompts.height, prompts.is_negative_prompt, steps, hires_steps))

    def encode_first_stage(x):
        return 0.13025 * sgm.distributions.DiagonalGaussianDistribution(vae.quant_conv(vae.encoder(x))).sample()

    model = types.SimpleNamespace(first_stage_model=vae, encode_first_stage=encode_first_stage, get_first_stage_encoding=lambda x: x, sd_checkpoint_info=None)
    cpu = torch.device("cpu")
    devices = types.SimpleNamespace(torch_gc=lambda: None, autocast=contextlib.nullcontext, cpu=cpu, dtype=torch.float32, dtype_vae=torch.float32, test_for_nans=lambda x, y: None)
    state = types.SimpleNamespace(interrupted=False, nextjob=lambda: None, processing_has_refined_job_count=True)
    shared = types.SimpleNamespace(opts=ref.opts, state=state, device=cpu, sd_model=model,
                                   latent_upscale_modes=upscale.LATENT_MODES, latent_upscale_default_mode="Latent",
                                   sd_upscalers=a1111_images.resize_image.__globals__["shared"].sd_upscalers,
                                   prompt_styles=types.SimpleNamespace(apply_styles_to_prompt=lambda x, _: x, apply_negative_styles_to_prompt=lambda x, _: x))
    modes = {"Full": 0}
    to_samples = ref.function("modules/sd_samplers_common.py", "images_tensor_to_samples", approximation_indexes=modes, opts=ref.opts, shared=shared,
                              devices=devices, torch=torch)
    decode = ref.function("modules/processing.py", "decode_latent_batch", devices=devices, shared=shared, errors=None,
                          DecodedSamples=type("DecodedSamples", (list,), {}), decode_first_stage=lambda m, x: vae.decode(1.0 / 0.13025 * x))
    scope = dict(
        dataclass=dataclass, field=field, Any=Any, StableDiffusionProcessing=Processing, opts=ref.opts, shared=shared, state=state, devices=devices,
        opt_f=8, torch=torch, np=np, Image=Image, images=a1111_images, rng=ref.rng, approximation_indexes=modes, images_tensor_to_samples=to_samples,
        decode_latent_batch=decode, prompt_parser=parser,
        sd_samplers=types.SimpleNamespace(create_sampler=lambda name, model: a1111_sampler.make(schedule.SAMPLERS_MAP[name]),
                                          find_sampler_config=schedule.SAMPLERS_MAP.get),
        sd_models=types.SimpleNamespace(SkipWritingToConfig=contextlib.nullcontext, reload_model_weights=lambda info: None,
                                        apply_token_merging=lambda model, ratio: None))
    cls = ref.function("modules/processing.py", "StableDiffusionProcessingTxt2Img", **scope)

    def start(p, c):
        for name in ("s_churn", "s_tmin", "s_noise"):
            setattr(p, name, getattr(ref.opts, name))
        p.s_tmax = ref.opts.s_tmax or float("inf")
        p.sd_model = model
        p.setup_prompts()
        p.seeds = p.all_seeds = [c.seed + (i if c.subseed_strength == 0 else 0) for i in range(c.batch_size)]
        p.subseeds = p.all_subseeds = [c.subseed + i for i in range(c.batch_size)]
        p.init(p.all_prompts, p.all_seeds, p.all_subseeds)

    def new_rng(p, c):
        return ref.rng.ImageRNG((4, c.height // 8, c.width // 8), p.seeds, subseeds=p.subseeds, subseed_strength=c.subseed_strength,
                                seed_resize_from_h=c.seed_resize_from_h, seed_resize_from_w=c.seed_resize_from_w)

    def run(c, settings, init_only=False):
        ref.reset(no_dpmpp_sde_batch_determinism=False, img2img_fix_steps=False, inpainting_mask_weight=1.0, sd_vae_encode_method="Full",
                  use_old_hires_fix_width_height=False, enable_upscale_progressbar=False, persistent_cond_cache=True, **settings)
        h = c.hires
        p = cls(**{name: getattr(c, name) for name in Processing.__dataclass_fields__ if hasattr(c, name)}, enable_hr=True,
                denoising_strength=h.denoising_strength, hr_scale=h.scale, hr_upscaler=h.upscaler, hr_second_pass_steps=h.steps, hr_resize_x=h.resize_x,
                hr_resize_y=h.resize_y, hr_sampler_name=h.sampler_name, hr_scheduler=h.scheduler, hr_prompt=h.prompt, hr_negative_prompt=h.negative_prompt)
        start(p, c)
        if init_only:
            return None, p
        p.rng = new_rng(p, c)
        p.hr_prompts, p.hr_negative_prompts = p.all_hr_prompts, p.all_hr_negative_prompts
        p.firstpass_steps = schedule.SAMPLERS_MAP[c.sampler_name].total_steps(c.steps)
        with torch.no_grad():
            return p.sample(None, None, p.seeds, p.subseeds, p.subseed_strength, p.all_prompts), p

    # test_img2img.py uses the same parts
    run.scope, run.fields, run.start, run.new_rng, run.model, run.decode = scope, Processing.__dataclass_fields__, start, new_rng, model, decode
    return run


class FakeDenoiser:
    """In place of our CFGDenoiser."""

    made = []

    def __init__(self, model, cond, uncond, cfg_scale, settings, total_steps, empty_prompt, blend=None, threshold=None):
        self.last_cond, self.infotext, self.blend = None, {}, blend
        self.made.append((cfg_scale, total_steps))

    def __call__(self, x, sigma):
        self.last_cond = fake_denoised(x, sigma)
        return self.blend(self.last_cond) if self.blend else self.last_cond


BASE = GenerationConfig(prompt="a [b:c:0.5]", negative_prompt="n", width=64, height=96, steps=6, seed=5, subseed=9, batch_size=2)
CASES = [
    {"hires": {}},
    {"hires": {"upscaler": "Latent (nearest-exact)", "scale": 1.5, "denoising_strength": 0.4, "steps": 3}, "sampler_name": "Euler a"},
    {"hires": {"upscaler": "Latent (bicubic antialiased)", "resize_x": 120, "resize_y": 120, "denoising_strength": 1.0}, "sampler_name": "DPM++ SDE"},
    {"hires": {"upscaler": "tiny", "scale": 1.3, "denoising_strength": 0.5}, "sampler_name": "DPM++ 2M SDE"},
    {"hires": {"upscaler": "Lanczos", "resize_x": 96, "steps": 4, "denoising_strength": 0.3, "sampler_name": "DPM++ 3M SDE", "scheduler": "Karras"}},
    {"hires": {"upscaler": "None", "resize_y": 200, "steps": 2, "denoising_strength": 0.7, "sampler_name": "Euler a", "prompt": "hr [d:e:0.5]",
               "negative_prompt": "hr n"}, "sampler_name": "DPM++ 2S a", "batch_size": 1, "subseed_strength": 0.3, "scheduler": "Karras"},
    {"hires": {"upscaler": "Nearest", "resize_x": 100, "resize_y": 90, "denoising_strength": 0.2, "scheduler": "SGM Uniform"},
     "seed_resize_from_w": 80, "seed_resize_from_h": 80, "sampler_name": "Euler", "subseed_strength": 0.2},
    {"hires": {"denoising_strength": 0.0, "upscaler": "Lanczos"}, "sampler_name": "Euler a"},
]
SETTINGS = [{"randn_source": "CPU"}, {"randn_source": "CPU", "img2img_extra_noise": 0.05, "eta_ancestral": 0.7, "s_churn": 2.0, "eta_noise_seed_delta": 7}]


def config_of(case):
    return replace(BASE, **{k: HiresConfig(**v) if k == "hires" else v for k, v in case.items()})


@pytest.mark.parametrize("settings", SETTINGS, ids=("plain", "options"))
@pytest.mark.parametrize("case", CASES, ids=range(len(CASES)))
def test_second_pass(a1111_txt2img, a1111_images, small, monkeypatch, case, settings):  # noqa: F811
    config = config_of(case)
    theirs, p = a1111_txt2img(config, settings)

    FakeDenoiser.made.clear()
    monkeypatch.setattr(pipeline, "CFGDenoiser", FakeDenoiser)
    monkeypatch.setattr(small, "upscalers", a1111_images.library)
    encoded, original = [], small._encode

    def encode(prompts, negative_prompts, c, *steps):
        encoded.append((prompts, negative_prompts, c.width, c.height, *steps[1:]))
        return original(prompts, negative_prompts, c, *steps)

    monkeypatch.setattr(small, "_encode", encode)
    stages = {}
    state = torch.get_rng_state()
    result = small.txt2img(config, EngineSettings(**settings), record=lambda name, value: stages.update({name: value}))
    assert torch.equal(torch.get_rng_state(), state)

    expected = torch.stack(list(theirs))
    mine = small.decode(stages["hires_latent"])
    assert mine.std() > 1e-3 and torch.equal(mine, expected)
    assert all(np.array_equal(a, b) for a, b in zip(result.images, pipeline.to_images(expected)))

    (_, negative, *size, _, first, second), (_, positive, *_) = p.conds
    assert encoded[1] == (positive, negative, *size, first, second)
    assert FakeDenoiser.made[1] == (7.0, schedule.SAMPLERS_MAP[p.hr_sampler_name or p.sampler_name].total_steps(p.hr_second_pass_steps or p.steps))

    values = {k: v(p, 0, p.prompt if k == "Hires prompt" else p.negative_prompt) if callable(v) else v for k, v in p.extra_generation_params.items()}
    values = {k: infotext.number(v) if isinstance(v, float) else v for k, v in values.items() if v is not None}
    assert list(result.extra.items()) == list(values.items())


@pytest.mark.parametrize("size", [(64, 96), (1024, 1024), (832, 1216), (1000, 744)])
def test_target_size(a1111_txt2img, size):
    for h in [{"scale": 1.5}, {"scale": 1.37}, {"resize_x": 1500}, {"resize_y": 1500}, {"resize_x": 1504, "resize_y": 2000}, {"resize_x": 2000, "resize_y": 1504}]:
        _, p = a1111_txt2img(replace(BASE, width=size[0], height=size[1], hires=HiresConfig(**h)), {}, init_only=True)
        assert pipeline.hires_size(*size, HiresConfig(**h)) == (p.hr_upscale_to_x, p.hr_upscale_to_y, p.truncate_x, p.truncate_y)


def test_with_the_real_parts(small):  # noqa: F811
    """No fakes: LoRA-free prompts, the small UNet, progress and interrupt."""
    config = replace(BASE, batch_size=1, steps=3, hires=HiresConfig(steps=2, prompt="other"))

    class Count(pipeline.Monitor):
        passes, steps, stop_after = 0, [], 99

        def interrupted(self):
            return self.passes >= self.stop_after

        def pass_started(self, steps):
            self.steps = [*self.steps, steps]

        def pass_done(self):
            self.passes += 1

    monitor = Count()
    result = small.txt2img(config, monitor=monitor)
    assert result.images[0].size == (128, 192) and (monitor.passes, monitor.steps) == (2, [3, 2])
    assert "Size: 64x96" in result.infotexts[0] and "Hires prompt: other" in result.infotexts[0]
    stopped = Count()
    stopped.stop_after = 1  # between the passes: the enlarged first pass
    assert small.txt2img(config, monitor=stopped).images[0].size == (128, 192)
    for change, text in (({"upscaler": "nope"}, "nope"), ({"denoising_strength": 2}, "between 0 and 1"), ({"sampler_name": "x"}, "sampler"),
                         ({"scale": 0.1}, "at least 64")):
        with pytest.raises(GenerationError, match=text):
            small.txt2img(replace(config, hires=HiresConfig(**change)))


def test_lora_hashes_of_both_passes():
    first = {"Hires schedule type": None, "Lora hashes": "a: 1, b: 2", "Schedule type": "Karras"}
    assert pipeline.add_second_pass(first, {"Lora hashes": "b: 2, c: 3", "Schedule type": "Karras"}) == {**first, "Lora hashes": "a: 1, b: 2, c: 3"}
