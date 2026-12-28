"""PNG text against A1111's writer and reader, and the pipeline on small models."""

import json
import math
import re
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import A1111, randomize
from kyoko import cli
from kyoko.config import EngineSettings, GenerationConfig
from kyoko.engine import hashes, infotext, pipeline, rng, schedule, text
from kyoko.engine.checkpoint import SDXLModel
from kyoko.engine.pipeline import GenerationError, Pipeline
from kyoko.engine.unet import UNet, UNetConfig
from kyoko.engine.vae import VAE, VAEConfig
from kyoko.prompt import parser
from test_lora import Maker
from test_samplers import a1111_sampler  # noqa: F401
from test_text import SMALL_G, SMALL_L

PROMPTS = [("a lighthouse, sunset", "blurry"), ("no negative", ""), ("two\nlines: with, marks", 'a "quoted" word\nsecond line'),
           ("灯台, <lora:some name:0.5>, (sea:1.2)", "low quality")]


# --- PNG text -------------------------------------------------------------------------------------

@pytest.fixture
def reader(ref):
    """infotext_utils.parse_generation_parameters and images.read_info_from_image."""
    source = (A1111 / "modules/infotext_utils.py").read_text(encoding="utf-8")
    scope = {"re": re, "json": json, "shared": types.SimpleNamespace(opts=ref.opts), "prompt_parser": ref.prompt_parser}
    for line in re.findall(r"^re_\w+ = .*$", source, re.M):
        exec(line, scope)
    from packaging import version
    ref.reset(infotext_skip_pasting=[], infotext_styles="Ignore", auto_backcompat=True, use_old_hires_fix_width_height=False)
    versions = types.SimpleNamespace(**{k: version.parse(v) for k, v in {
        "v160": "1.6.0", "v170_tsnr": "v1.7.0-225", "v180": "1.8.0"}.items()})
    versions.parse_version = ref.function("modules/infotext_versions.py", "parse_version", re=re, version=version)
    versions.backcompat = ref.function("modules/infotext_versions.py", "backcompat", shared=scope["shared"], **vars(versions))
    scope["infotext_versions"] = versions
    file = "modules/infotext_utils.py"
    scope["processing"] = types.SimpleNamespace(old_hires_fix_first_pass_dimensions=ref.function(
        "modules/processing.py", "old_hires_fix_first_pass_dimensions", math=math))
    for name in ("unquote", "quote", "restore_old_hires_fix_params"):
        scope[name] = ref.function(file, name, **scope)
    parse = ref.function(file, "parse_generation_parameters", **scope)
    piexif = types.SimpleNamespace()  # only for images with exif
    read = ref.function("modules/images.py", "read_info_from_image", Image=Image, piexif=piexif, IGNORED_INFO_KEYS=set())
    return types.SimpleNamespace(parse=parse, read=read, quote=scope["quote"])


CONFIGS = [
    {},
    {"cfg_scale": 5.5, "sampler_name": "Euler a", "width": 832, "height": 1216},
    {"subseed_strength": 0.3, "seed_resize_from_w": 512, "seed_resize_from_h": 768},
]
SETTINGS = [{}, {"randn_source": "GPU"}, {"CLIP_stop_at_last_layers": 2, "randn_source": "CPU"}, {"eta_noise_seed_delta": 31337},
            {"eta_noise_seed_delta": 31337, "eta_ancestral": 0.0}]


@pytest.mark.parametrize("settings", SETTINGS, ids=str)
@pytest.mark.parametrize("config", CONFIGS, ids=str)
def test_same_text(ref, reader, config, settings):
    c, s = GenerationConfig(**config), EngineSettings(**settings)
    sampler = schedule.SAMPLERS_MAP[c.sampler_name]
    file = "modules/processing.py"
    ref.reset(add_model_hash_to_info=True, add_model_name_to_info=True, add_vae_hash_to_info=True, add_vae_name_to_info=True,
              add_version_to_infotext=True, add_user_name_to_info=False, **settings)
    uses_ensd = ref.function("modules/sd_samplers_common.py", "is_sampler_using_eta_noise_seed_delta", sd_samplers=types.SimpleNamespace(
        find_sampler_config=lambda name: sampler))
    create = ref.function(
        file, "create_infotext", opts=ref.opts, shared=types.SimpleNamespace(opts=ref.opts), devices=types.SimpleNamespace(fp8=False),
        program_version=lambda: infotext.VERSION, infotext_utils=types.SimpleNamespace(quote=reader.quote),
        sd_samplers_common=types.SimpleNamespace(is_sampler_using_eta_noise_seed_delta=uses_ensd), errors=None)
    extra = {"Lora hashes": "a: 1234, b: 5678", "Schedule type": "Karras", "Eta": 0.5, "Pad conds": True}
    p = types.SimpleNamespace(
        get_token_merging_ratio=lambda for_hr=False: 0, restore_faces=False, tiling=False, is_using_inpainting_conditioning=False,
        extra_generation_params=extra, sd_model_hash="0123456789", sd_model_name="some model", sd_vae_hash=None, sd_vae_name=None,
        eta=None, sampler=types.SimpleNamespace(eta=s.eta_ancestral), user=None, **c.__dict__)
    p.cfg_scale = int(p.cfg_scale) if p.cfg_scale == int(p.cfg_scale) else p.cfg_scale  # as the UI sends it
    for prompt, negative in PROMPTS:
        theirs = create(p, [prompt], [42], [43], index=0, all_negative_prompts=[negative])
        mine = infotext.create_infotext(c, s, prompt, negative, 42, 43, "some model", "0123456789", extra)
        assert mine == theirs


@pytest.mark.parametrize("label", [s.label for s in schedule.SAMPLERS])
@pytest.mark.parametrize("options", [
    {}, {"eta_ancestral": 0.6, "s_noise": 1.03, "sgm_noise_multiplier": True},
    {"s_churn": 5.0, "s_tmin": 0.5, "s_tmax": 8.0, "always_discard_next_to_last_sigma": True},
    {"sigma_min": 0.1, "sigma_max": 10.0, "rho": 5.0},
], ids=str)
@pytest.mark.parametrize("scheduler", ["Automatic", "Karras", "Beta", "SGM Uniform"])
def test_sampler_entries(a1111_sampler, label, options, scheduler):  # noqa: F811
    options = {"randn_source": "CPU", **options}
    a1111_sampler(schedule.SAMPLERS_MAP[label], options, "cpu", 3, scheduler)
    model = schedule.DiscreteSchedule(schedule.sdxl_alphas_cumprod())
    mine = infotext.sampling_params(GenerationConfig(sampler_name=label, scheduler=scheduler), EngineSettings(**options), model)
    assert list(mine.items()) == list(a1111_sampler.infotext.items())


@pytest.mark.parametrize("prompt,negative", PROMPTS)
def test_png_info(reader, tmp_path, prompt, negative):
    config = GenerationConfig(width=832, height=1216, cfg_scale=5.5, sampler_name="DPM++ 2M")
    extra = {"Schedule type": "Karras", "Lora hashes": "a: 1234, b: 5678"}
    written = infotext.create_infotext(config, EngineSettings(randn_source="CPU"), prompt, negative, 42, 0, "model", "0123456789", extra)
    infotext.save_png(Image.new("RGB", (8, 8)), tmp_path / "a.png", written)
    found, _ = reader.read(Image.open(tmp_path / "a.png"))
    assert found == written
    values = reader.parse(found)
    expected = {"Prompt": prompt, "Negative prompt": negative, "Steps": "20", "Sampler": "DPM++ 2M", "Schedule type": "Karras",
                "CFG scale": "5.5", "Seed": "42", "Size-1": "832", "Size-2": "1216", "Model hash": "0123456789", "Model": "model",
                "RNG": "CPU", "Lora hashes": "a: 1234, b: 5678"}
    assert {k: values[k] for k in expected} == expected
    assert "Downcast alphas_cumprod" not in values and "Old prompt editing timelines" not in values


# --- pipeline -------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small():
    width = SMALL_L.width + SMALL_G.width
    unet = UNet(UNetConfig(model_channels=32, transformer_depth=(1, 1, 2), num_head_channels=16, context_dim=width,
                           adm_in_channels=SMALL_G.width + 6 * 256))
    vae = VAE(VAEConfig(ch=32))
    parts = [randomize(m, i) for i, m in enumerate((unet, vae, text.ClipL(SMALL_L), text.ClipG(SMALL_G)))]
    for part in parts:
        part.requires_grad_(False)
    return Pipeline(SDXLModel(*parts), "cpu")


SMALL_CONFIG = GenerationConfig(prompt="a [cat:dog:0.5] AND (house:1.2)", negative_prompt="", width=64, height=96, steps=4, seed=5)


def pixels(result):
    return [np.asarray(image) for image in result.images]


def test_parts_are_joined_as_in_a1111(ref, small):
    """The steps of process_images_inner(), written out with the tested parts."""
    from kyoko.engine.denoiser import CFGDenoiser, ModelDenoiser, UNetRunner
    from kyoko.engine.samplers import sample

    c, s = SMALL_CONFIG, EngineSettings()
    sampler = schedule.SAMPLERS_MAP["DPM++ 2M"]
    conditioner = text.Conditioner(small.model.clip_l, small.model.clip_g, *small.tokenizers, s)
    with torch.no_grad():
        uncond = parser.get_learned_conditioning(conditioner, parser.SdConditioning([""], is_negative_prompt=True, width=64, height=96), 4)
        cond = parser.get_multicond_learned_conditioning(conditioner, parser.SdConditioning([c.prompt], width=64, height=96), 4)
        model = schedule.DiscreteSchedule(schedule.sdxl_alphas_cumprod())
        denoiser = CFGDenoiser(ModelDenoiser(UNetRunner(small.model.unet), model), cond, uncond, 7.0, s, 4)
        latent = sample(denoiser, rng.ImageRNG((4, 12, 8), [5], s), schedule.get_sigmas(model, sampler, "Automatic", 4, s), sampler, s)
        # sd_samplers_common.decode_first_stage, processing.py: clamp and truncate
        decoded = small.model.vae.decode(1.0 / 0.13025 * latent)[0]
    x = torch.clamp((decoded + 1.0) / 2.0, min=0.0, max=1.0)
    expected = (255.0 * np.moveaxis(x.numpy(), 0, 2)).astype(np.uint8)
    result = small.txt2img(c)
    assert result.images[0].size == (64, 96) and expected.std() > 1
    assert np.array_equal(pixels(result)[0], expected)
    assert result.images[0].info["parameters"] == result.infotexts[0]


def test_batches(small):
    """Batch count gives the images of separate runs, with seeds counting up."""
    from dataclasses import replace
    result = small.txt2img(replace(SMALL_CONFIG, n_iter=2, batch_size=2))
    assert result.seeds == [5, 6, 7, 8]
    second = small.txt2img(replace(SMALL_CONFIG, seed=7, batch_size=2))
    for a, b in zip(pixels(result)[2:], pixels(second)):
        assert np.array_equal(a, b)
    varied = small.txt2img(replace(SMALL_CONFIG, batch_size=2, subseed=9, subseed_strength=0.4))
    assert varied.seeds == [5, 5]
    assert "Variation seed: 10, Variation seed strength: 0.4" in varied.infotexts[1]
    assert not np.array_equal(*pixels(varied))


def test_lora_in_prompt(small, tmp_path):
    from dataclasses import replace
    from kyoko.engine.lora import LoraLibrary
    Maker(small.merger.layers).file(tmp_path, "lora", "style")
    small.loras = LoraLibrary(tmp_path)
    plain = small.txt2img(SMALL_CONFIG)
    styled = small.txt2img(replace(SMALL_CONFIG, prompt=SMALL_CONFIG.prompt + "<lora:style:0.5><lora:nope:1>"))
    assert not np.array_equal(pixels(plain)[0], pixels(styled)[0])
    assert styled.warnings == ["LoRA not found: nope"]
    assert f"Lora hashes: \"style: {small.loras.files['style'].short_hash}\"" in styled.infotexts[0]
    assert "<lora:style:0.5>" in styled.infotexts[0]
    assert np.array_equal(pixels(small.txt2img(SMALL_CONFIG))[0], pixels(plain)[0])


def test_vae_retries_in_float32(small, monkeypatch):
    vae = small.model.vae
    original, seen = vae.decode, []

    def decode(z):
        seen.append(z.dtype)
        return original(z) if z.dtype == torch.float32 else torch.full((1, 3, 8, 8), float("nan"))

    monkeypatch.setattr(vae, "decode", decode)
    vae.to(torch.float16)
    small.decode(torch.zeros(2, 4, 8, 8))
    assert seen == [torch.float16, torch.float32, torch.float32]
    monkeypatch.setattr(vae, "decode", lambda z: torch.full((1, 3, 8, 8), float("nan")))
    with pytest.raises(GenerationError, match="NaN"):
        small.decode(torch.zeros(1, 4, 8, 8))


def test_config_errors():
    for values, message in [({"sampler_name": "x"}, "sampler"), ({"scheduler": "x"}, "scheduler"), ({"width": 8}, "at least 64"),
                            ({"steps": 0}, "steps")]:
        with pytest.raises(GenerationError, match=message):
            pipeline.check_config(GenerationConfig(**values))


def test_hashes(tmp_path):
    import hashlib
    path, cache = tmp_path / "a", tmp_path / "c" / "hashes.json"
    path.write_bytes(b"one")
    assert hashes.file_sha256(path, cache) == hashlib.sha256(b"one").hexdigest()
    path.write_bytes(b"other")
    assert hashes.file_sha256(path, cache) == hashes.file_sha256(path) == hashlib.sha256(b"other").hexdigest()


def test_cli_arguments(tmp_path):
    values = cli.parse_settings(["randn_source=CPU", "eta_ancestral=0.5", "CLIP_stop_at_last_layers=2", "pad_cond_uncond=true"])
    assert values == {"randn_source": "CPU", "eta_ancestral": 0.5, "CLIP_stop_at_last_layers": 2, "pad_cond_uncond": True}
    for bad in ("nope=1", "eta_ancestral", "eta_ancestral=x", "pad_cond_uncond=1"):
        with pytest.raises(SystemExit):
            cli.parse_settings([bad])
    assert cli.next_number(tmp_path) == 0
    (tmp_path / "00007-123.png").touch()
    assert cli.next_number(tmp_path) == 8
