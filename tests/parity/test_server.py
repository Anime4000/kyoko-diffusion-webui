"""The HTTP API. Requests go through a real server on 127.0.0.1. Field names, defaults and helpers are compared
with A1111's source."""

import ast
import base64
import functools
import io
import json
import math
import re
import threading
import time
import types
import urllib.error
import urllib.request
from dataclasses import replace

import numpy as np
import pytest
import torch
import uvicorn
from PIL import Image, ImageColor

from conftest import A1111, REFS
from kyoko.config import EngineSettings, GenerationConfig, HiresConfig, Img2ImgConfig
from kyoko.engine import infotext, schedule
from kyoko.engine.lora import LoraLibrary
from kyoko.engine.pipeline import Monitor
from kyoko.server import images, models, options
from kyoko.server.app import create_app, lora_metadata
from kyoko.server.checkpoints import CheckpointInfo, CheckpointList
from kyoko.server.service import RequestError, Service, apply_infotext, make_config, make_settings
from test_lora import Maker
from test_pipeline import reader, small  # noqa: F401

# --- names and defaults ---------------------------------------------------------------------------


def dataclass_fields(name):
    """{field: default} of the fields a request can set."""
    tree = ast.parse((A1111 / "modules/processing.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    return {n.target.id: ast.literal_eval(n.value) for n in node.body
            if isinstance(n, ast.AnnAssign) and not isinstance(n.value, ast.Call)}


@pytest.mark.parametrize("name,model", [("Txt2Img", models.Txt2ImgRequest), ("Img2Img", models.Img2ImgRequest)])
def test_request_fields(ref, name, model):
    tree = ast.parse((A1111 / "modules/api/models.py").read_text(encoding="utf-8"))
    values = {n.targets[0].id: n.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    hidden = ast.literal_eval(values["API_NOT_ALLOWED"])
    expected = {**dataclass_fields("StableDiffusionProcessing"), **dataclass_fields(f"StableDiffusionProcessing{name}")}
    # A1111 reads the class parents last, so the parent's default wins
    expected.update(dataclass_fields("StableDiffusionProcessing"))
    expected = {k: v for k, v in expected.items() if k not in hidden}
    extra = values[f"StableDiffusion{name}ProcessingAPI"].func.value.args[2]
    for item in extra.elts:
        item = {k.value: v for k, v in zip(item.keys, item.values)}
        expected[item["key"].value] = ast.literal_eval(item["default"])
    assert {k: f.default for k, f in model.model_fields.items()} == expected


def test_answer_fields(ref):
    tree = ast.parse((A1111 / "modules/api/models.py").read_text(encoding="utf-8"))
    theirs = {n.name: [x.target.id for x in n.body if isinstance(x, ast.AnnAssign)] for n in tree.body if isinstance(n, ast.ClassDef)}
    for mine, name in [("Txt2ImgResponse", "TextToImageResponse"), ("Img2ImgResponse", "ImageToImageResponse")] + [(x, x) for x in (
            "PNGInfoRequest", "PNGInfoResponse", "ProgressResponse", "SamplerItem", "SchedulerItem", "SDModelItem", "UpscalerItem", "LatentUpscalerModeItem")]:
        assert list(getattr(models, mine).model_fields) == theirs[name], name


def test_option_defaults(ref):
    if not (REFS / "a1111-sd-webui-tagcomplete").exists():
        pytest.skip("Run: python scripts/fetch_refs.py")
    defaults = {**ref.wildcard_defaults(), **ref.option_defaults(), **ref.option_defaults(REFS / "a1111-sd-webui-tagcomplete/scripts/tag_autocomplete_helper.py")}
    for name, value in {**options.DEFAULTS, "randn_source": "GPU"}.items():  # CPU here, on purpose
        assert defaults[name] == value, name
    for name, allowed in options.UNSUPPORTED.items():
        if name in defaults:
            assert defaults[name] in allowed, name


def test_infotext_option_names(ref):
    source = (A1111 / "modules/shared_options.py").read_text(encoding="utf-8")
    theirs = {m[2]: m[1] for m in re.finditer(r"""^\s+['"](\w+)['"]: +OptionInfo\(.*infotext=['"]([^'"]+)['"]""", source, re.M)}
    for label, name in options.FROM_INFOTEXT.items():
        assert theirs[label] == name


def test_sampler_names(ref):
    others = [types.SimpleNamespace(name=n, options={}) for n in schedule.OTHER_SAMPLERS]
    mine = [types.SimpleNamespace(name=s.label, options=s.options) for s in schedule.SAMPLERS]
    schedulers = types.SimpleNamespace(schedulers=schedule.SCHEDULERS, schedulers_map=schedule.SCHEDULERS_MAP)
    original = ref.function("modules/sd_samplers.py", "get_sampler_and_scheduler", functools=functools, samplers=mine, sd_schedulers=schedulers,
                            all_samplers_map={s.name: s for s in mine + others})
    names = [s.name for s in mine + others] + [None, "", "nope", "Euler Karras", "DPM++ 2M Karras", "DPM++ 2M SDE Exponential",
                                               "DPM++ 2M SGMUniform", "Euler a sgm_uniform", "k_euler_a", "LMS Karras", "DDIM", "x DDIM"]
    for name in names:
        for scheduler in (None, "", "Automatic", "Karras", "karras", "Exponential", "nope"):
            for convert in (True, False):
                assert schedule.resolve_sampler(name, scheduler, convert) == original(name, scheduler, convert_automatic=convert)


def test_sampler_aliases(kdiff):
    source = (A1111 / "modules/sd_samplers_kdiffusion.py").read_text(encoding="utf-8")
    for s in schedule.SAMPLERS:
        found = re.search(rf"\('{re.escape(s.label)}', '\w+', (\[.*?\]), ", source)
        assert ast.literal_eval(found[1]) == list(s.aliases)
    source = (A1111 / "modules/sd_schedulers.py").read_text(encoding="utf-8")
    assert re.findall(r"aliases=(\[.*?\])", source) == ['["SGMUniform"]']


# --- PNG text -------------------------------------------------------------------------------------

TEXTS = [
    "", "only a prompt", "a, (b:1.2)\nNegative prompt: c\nd\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1, Size: 832x1216",
    "a [b:c:0.5]\nSteps: 20, Sampler: DDIM, CFG scale: 7, Seed: 1, Size: 512x512, Version: v1.5.1",
    "a\nSteps: 20, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 1, Version: v1.6.0-2-gabcdef",
    "a\nSteps: 20, Sampler: Euler, Seed: 1, Version: v1.7.0-225-gabcdef12, Refiner: x [123], Refiner switch at: 0.8",
    "a\nSteps: 20, Sampler: Euler, Seed: 1, Version: v1.7.0-224-gabcdef12", "a\nSteps: 20, Sampler: Euler, Seed: 1, Version: 1.10.1",
    "a\nSteps: 20, Sampler: Euler, Seed: 1, Version: 1.8.0-RC, Refiner: x", "a\nSteps: 20, Sampler: Euler, Seed: 1, Version: f0.0.17v1.8.0rc",
    "a\nSteps: 20, Sampler: Euler, Seed: 1, Hypernet: h, Hypernet strength: 0.5",
    "a\nSteps: 20, Sampler: Euler, Seed: 1, Size: 1024x768, First pass size: 0x0, Denoising strength: 0.7",
    "a\nSteps: 20, Sampler: Euler, Seed: 1, Size: 1024x768, First pass size: 512x384, Denoising strength: 0.7",
    'a\nSteps: 20, Sampler: Euler, Seed: 1, Lora hashes: "a: 1, b: 2", Hires resize: 0x1024, Hires prompt: "x\\n\\"y\\", z", Clip skip: 2',
    "a BREAK b\nSteps: 20, Sampler: Euler, Seed: 1, FP8 weight: Enable", "a\nSteps: 20, Sampler: Euler, Seed: 1, Emphasis: No norm, RNG: CPU",
    "Negative prompt: x\nSteps: 20, Sampler: Euler, Seed: 1", "a: b, c: d, e: f", "a\n\n b \nSteps: 20, Sampler: Euler",
]


@pytest.mark.parametrize("text", TEXTS, ids=range(len(TEXTS)))
def test_parse_infotext(reader, text):  # noqa: F811
    assert infotext.parse_infotext(text) == reader.parse(text)


def test_jpeg_and_webp_text():
    image = Image.new("RGB", (64, 64), "red")
    image.info["parameters"] = "灯台, sea\nSteps: 20"
    for kind in images.FORMATS:
        buffer = io.BytesIO()
        images.write_image(image, buffer, {**options.DEFAULTS, "samples_format": kind})
        text, items = infotext.read_infotext(Image.open(buffer))
        assert text == image.info["parameters"] and "exif" not in items


# --- pictures -------------------------------------------------------------------------------------

def test_grid_and_preview(ref):
    from kyoko.server.images import image_grid, preview_images
    callbacks = types.SimpleNamespace(ImageGridLoopParams=lambda i, c, r: types.SimpleNamespace(imgs=i, cols=c, rows=r),
                                      image_grid_callback=lambda p: None)
    grid = ref.function("modules/images.py", "image_grid", opts=ref.opts, math=math, script_callbacks=callbacks, Image=Image, ImageColor=ImageColor)
    model = types.SimpleNamespace(is_sd3=False, is_sdxl=True)
    cheap = ref.function("modules/sd_vae_approx.py", "cheap_approximation", shared=types.SimpleNamespace(sd_model=model), torch=torch)
    convert = ref.function("modules/sd_samplers_common.py", "single_sample_to_image", torch=torch, np=np, Image=Image,
                           samples_to_images_tensor=lambda x, _: cheap(x))
    latents = torch.randn(7, 4, 6, 5, generator=torch.Generator().manual_seed(0))
    pictures = preview_images(latents)
    for a, b in zip(pictures, latents):
        assert np.array_equal(a, convert(b))
    for count in range(1, 8):
        for change in ({}, {"n_rows": 0}, {"n_rows": 3}, {"grid_prevent_empty_spots": True, "grid_background_color": "#123456"}):
            values = {**options.DEFAULTS, **change}
            ref.reset(**values)
            assert np.array_equal(image_grid(pictures[:count], 2, values), grid(pictures[:count], 2))


# --- checkpoints ----------------------------------------------------------------------------------

def test_checkpoint_names(tmp_path, monkeypatch):
    monkeypatch.setattr(CheckpointList, "_check", staticmethod(lambda path: None))
    (tmp_path / "sub").mkdir()
    for name in ("b10.safetensors", "b9.safetensors", "sub/c.safetensors", "x.vae.safetensors", "y.ckpt"):
        (tmp_path / name).write_bytes(name.encode())
    from kyoko.engine.hashes import file_sha256
    cache = tmp_path / "hashes.json"
    full = file_sha256(tmp_path / "b9.safetensors", cache)
    found = CheckpointList(tmp_path, cache)
    assert [x.path.name for x in found.items] == ["b9.safetensors", "b10.safetensors", "c.safetensors"]
    nine = found.items[0]
    assert (nine.title, nine.hash, nine.sha256) == (f"b9.safetensors [{full[:10]}]", full[:10], full)
    assert found.items[2].model_name == "sub_c" and found.items[2].hash is None
    for name in ("b9", "b9.safetensors", nine.title, full[:10], full, f"b9 [{full[:10]}]"):
        assert found.find(name) is nine
    assert found.find("b") is None and found.closest("b10.safetensors [ffffffffff]") is found.items[1]
    assert found.closest("nope") is None


def test_other_models_are_left_out(tmp_path):
    from safetensors.torch import save_file
    save_file({"model.diffusion_model.x": torch.zeros(1)}, tmp_path / "sd15.safetensors")
    (tmp_path / "broken.safetensors").write_bytes(b"no")
    assert CheckpointList(tmp_path, tmp_path / "h.json").items == []


# --- requests without a server --------------------------------------------------------------------

def test_make_config_and_settings():
    make = lambda **kw: make_config(models.Txt2ImgRequest(**kw))  # noqa: E731
    assert make(prompt="a") == GenerationConfig(prompt="a", width=512, height=512, steps=50, sampler_name="Euler", scheduler="Automatic",
                                                 seed_resize_from_w=-1, seed_resize_from_h=-1)
    assert make(sampler_index="Euler a", seed=None, cfg_scale=5).sampler_name == "Euler a"
    old = make(sampler_name="DPM++ 2M Karras", steps=20.0, width=832.7)
    assert (old.sampler_name, old.scheduler, old.steps, old.width) == ("DPM++ 2M", "Automatic", 20, 832)
    assert make(sampler_name="Euler", scheduler="karras").scheduler == "Karras"
    with pytest.raises(RequestError, match="LMS"):
        make(sampler_name="LMS Karras")

    chosen = options.Options()
    request = models.Txt2ImgRequest(eta=0.5, s_churn=3, s_noise=1.1, s_tmax=0)
    settings = make_settings(request, chosen)
    assert (settings.eta_ancestral, settings.s_churn, settings.s_noise) == (0.5, 3, 1.1)
    chosen.update({"s_churn": "7", "CLIP_stop_at_last_layers": 2.0, "pad_cond_uncond": "False"})
    settings = make_settings(request, chosen)
    assert (settings.s_churn, settings.CLIP_stop_at_last_layers, settings.pad_cond_uncond) == (7, 2, False)


def test_hires_request():
    make = lambda **kw: make_config(models.Txt2ImgRequest(enable_hr=True, **kw))  # noqa: E731
    assert make().hires == HiresConfig()
    found = make(hr_scale=1.5, hr_upscaler="Latent", denoising_strength=0, hr_sampler_name="DPM++ 2M Karras", hr_scheduler="Use same scheduler", hr_prompt=None)
    assert found.hires == HiresConfig(0, 1.5, upscaler="Latent", sampler_name="DPM++ 2M")  # its own schedule is Karras
    assert make(hr_sampler_name="Use same sampler", hr_scheduler="karras").hires == HiresConfig(scheduler="Karras")
    assert make(firstphase_width=320, firstphase_height=256).width == 320
    with pytest.raises(RequestError, match="LMS"):
        make(hr_sampler_name="LMS")

    text = ("a\nSteps: 9, Sampler: Euler a, Seed: 1, Size: 64x64, Denoising strength: 0.4, Hires sampler: DPM++ 2M, Hires prompt: b, "
            "Hires upscale: 1.5, Hires steps: 3, Hires upscaler: Lanczos, Version: v1.10.1")
    request = models.Txt2ImgRequest(infotext=text)
    apply_infotext(request, options.Options())
    assert make_config(request).hires == HiresConfig(0.4, 1.5, 0, 0, "Lanczos", 3, "DPM++ 2M", None, "b", "")


def test_infotext_in_request():
    text = ("a cat\nNegative prompt: bad\nSteps: 12, Sampler: Euler a, Schedule type: Karras, CFG scale: 5.5, Seed: 42, Size: 832x1216, "
            "Model hash: 0123456789, Clip skip: 2, RNG: CPU, Version: v1.10.1")
    request = models.Txt2ImgRequest(infotext=text, steps=8, override_settings={"randn_source": "NV"})
    apply_infotext(request, options.Options())
    config = make_config(request)
    assert (config.prompt, config.negative_prompt, config.steps, config.cfg_scale) == ("a cat", "bad", 8, 5.5)
    assert (config.sampler_name, config.scheduler, config.seed, config.width, config.height) == ("Euler a", "Karras", 42, 832, 1216)
    assert request.override_settings["randn_source"] == "NV"
    assert request.override_settings["CLIP_stop_at_last_layers"] == 2
    assert request.override_settings["sd_model_checkpoint"] == "0123456789"

    # A1111 leaves RNG out when it is GPU, its default. Ours is CPU.
    request = models.Txt2ImgRequest(infotext=text.replace(" RNG: CPU,", ""))
    apply_infotext(request, options.Options())
    assert request.override_settings["randn_source"] == "GPU"


def test_options_file(tmp_path):
    first = options.Options(tmp_path / "config.json")
    with pytest.raises(options.OptionError):
        first.update({"randn_source": "NV", "eta_ancestral": "x"})
    assert first["randn_source"] == "CPU"
    first.update({"randn_source": "NV", "sd_vae": "some.vae"})
    first.save()
    second = options.Options(tmp_path / "config.json")
    assert second["randn_source"] == "NV" and second.unsupported() == ["option sd_vae is not supported"]
    assert second.engine_settings() == EngineSettings(randn_source="NV")


# --- through HTTP ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def server(small, tmp_path_factory):  # noqa: F811
    folder = tmp_path_factory.mktemp("server")
    (folder / "models").mkdir()
    (folder / "loras").mkdir()
    path = folder / "models" / "tiny.safetensors"
    path.write_bytes(b"tiny")
    Maker(small.merger.layers).file(folder / "loras", "lora", "style")
    loras = LoraLibrary(folder / "loras")
    checkpoints = CheckpointList(None, folder / "hashes.json")
    checkpoints.items = [CheckpointInfo(path.resolve(), path.name)]
    small.loras, small.model.path = loras, path
    service = Service(checkpoints, loras, options.Options(folder / "config.json"), folder / "out", device="cpu")
    service.pipeline, service.loaded = small, path.resolve()

    running = uvicorn.Server(uvicorn.Config(create_app(service), host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    while not running.started:
        assert thread.is_alive()
        time.sleep(0.01)
    port = running.servers[0].sockets[0].getsockname()[1]
    root = f"http://127.0.0.1:{port}"

    def call(address, body=None, method=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(root + (address if address.startswith("/") else f"/sdapi/v1/{address}"), data, method=method,
                                         headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                return answer.status, json.loads(answer.read() or "null")
        except urllib.error.HTTPError as error:
            text = error.read().decode()
            return error.code, json.loads(text) if text.startswith("{") else text

    yield types.SimpleNamespace(call=call, address=root, service=service, folder=folder)
    running.should_exit = True
    thread.join(10)


def open_image(text):
    return Image.open(io.BytesIO(base64.b64decode(text)))


REQUEST = {  # the fields clients of A1111 usually send
    "prompt": "a cat <lora:style:0.5>", "negative_prompt": "bad", "seed": 5, "steps": 3, "cfg_scale": 6, "width": 64, "height": 96,
    "sampler_name": "Euler a", "scheduler": "Automatic", "batch_size": 1, "n_iter": 1, "restore_faces": False, "tiling": False,
    "enable_hr": False, "denoising_strength": 0, "override_settings": {"CLIP_stop_at_last_layers": 2, "randn_source": "NV"},
    "override_settings_restore_afterwards": True, "alwayson_scripts": {}, "send_images": True, "save_images": False, "styles": [],
    "an_unknown_field": 1,
}


def test_wildcards(server, small, tmp_path):  # noqa: F811
    (tmp_path / "color.txt").write_text("red\nblue\ngreen")
    small.wildcards = tmp_path
    try:
        body = {**REQUEST, "prompt": "a __color__ cat", "n_iter": 4, "steps": 1, "override_settings": {"return_grid": False}}
        info = json.loads(server.call("txt2img", body)[1]["info"])
        assert len(set(info["all_prompts"])) > 1 and "__" not in "".join(info["all_prompts"]) and info["prompt"] == info["all_prompts"][0]
        assert info["extra_generation_params"]["Wildcard prompt"] == "a __color__ cat"
        body["override_settings"]["wildcards_same_seed"] = True
        assert len(set(json.loads(server.call("txt2img", body)[1]["info"])["all_prompts"])) == 1
    finally:
        small.wildcards = None


def test_txt2img(server, small):  # noqa: F811
    status, answer = server.call("txt2img", REQUEST)
    assert status == 200
    expected = small.txt2img(GenerationConfig(prompt=REQUEST["prompt"], negative_prompt="bad", seed=5, steps=3, cfg_scale=6, width=64, height=96,
                                              sampler_name="Euler a"), EngineSettings(CLIP_stop_at_last_layers=2, randn_source="NV"))
    image = open_image(answer["images"][0])
    assert np.array_equal(image, expected.images[0])
    info = json.loads(answer["info"])
    assert image.info["parameters"] == expected.infotexts[0] == info["infotexts"][0]
    assert (info["seed"], info["all_seeds"], info["sampler_name"], info["clip_skip"]) == (5, [5], "Euler a", 2)
    assert answer["parameters"]["prompt"] == REQUEST["prompt"]
    assert server.service.options["randn_source"] == "CPU"  # restored
    assert not (server.folder / "out").exists()

    plain = server.call("txt2img", {**REQUEST, "disable_extra_networks": True})[1]
    assert not np.array_equal(open_image(plain["images"][0]), image)


def test_hires(server, small):  # noqa: F811
    request = {**REQUEST, "enable_hr": True, "hr_upscaler": "Lanczos", "hr_scale": 1.5, "hr_second_pass_steps": 2, "denoising_strength": 0.5}
    status, answer = server.call("txt2img", request)
    assert status == 200
    expected = small.txt2img(make_config(models.Txt2ImgRequest(**request)), EngineSettings(CLIP_stop_at_last_layers=2, randn_source="NV"))
    image = open_image(answer["images"][0])
    assert image.size == (96, 144) and np.array_equal(image, expected.images[0])
    assert "Denoising strength: 0.5, Clip skip: 2, RNG: NV" in image.info["parameters"]
    assert "Hires upscale: 1.5, Hires steps: 2, Hires upscaler: Lanczos" in image.info["parameters"]
    assert json.loads(answer["info"])["denoising_strength"] == 0.5


def as_text(image, kind="PNG", **options):
    with io.BytesIO() as data:
        image.save(data, kind, **options)
        return base64.b64encode(data.getvalue()).decode()


def test_img2img(server, small):  # noqa: F811
    start, mask = Image.effect_noise((80, 100), 60).convert("RGB"), Image.new("L", (80, 100))
    mask.paste(255, (20, 20, 50, 60))
    request = {**{k: v for k, v in REQUEST.items() if k != "enable_hr"}, "init_images": [as_text(start)], "denoising_strength": 0.6}
    settings = EngineSettings(CLIP_stop_at_last_layers=2, randn_source="NV")
    config = GenerationConfig(prompt=REQUEST["prompt"], negative_prompt="bad", seed=5, steps=3, cfg_scale=6, width=64, height=96, sampler_name="Euler a")
    for change, expected in [
        ({}, Img2ImgConfig((start,), 0.6)),
        ({"mask": as_text(mask), "mask_blur": 2, "inpainting_fill": 1, "inpaint_full_res": 0, "inpainting_mask_invert": 1, "resize_mode": 1},
         Img2ImgConfig((start,), 0.6, 1, mask, 2, 2, inpainting_fill=1, inpaint_full_res=False, inpainting_mask_invert=True)),
        ({"mask": "data:image/png;base64," + as_text(mask), "mask_blur_x": 0, "inpaint_full_res_padding": 4, "initial_noise_multiplier": 1.2},
         Img2ImgConfig((start,), 0.6, 0, mask, 0, 4, inpaint_full_res_padding=4)),
    ]:
        status, answer = server.call("img2img", {**request, **change})
        assert status == 200, answer
        mine = small.generate(replace(config, img2img=expected), replace(settings, initial_noise_multiplier=change.get("initial_noise_multiplier", 1.0)))
        image = open_image(answer["images"][0])
        assert np.array_equal(image, mine.images[0]) and image.info["parameters"] == mine.infotexts[0]
        assert answer["parameters"]["init_images"] is None and answer["parameters"]["mask"] is None and "include_init_images" not in answer["parameters"]
    assert "Denoising strength: 0.6" in mine.infotexts[0] and "Inpaint area: Only masked" in mine.infotexts[0]

    two = {**request, "init_images": [as_text(start)] * 2, "batch_size": 4, "save_images": True, "include_init_images": True}
    answer = server.call("img2img", two)[1]
    assert len(answer["images"]) == 3 and json.loads(answer["info"])["batch_size"] == 2 and len(answer["parameters"]["init_images"]) == 2
    assert len(list((server.folder / "out/img2img-images").rglob("*.png"))) == 2
    for change, code, text in (({"init_images": None}, 404, "Init image not found"), ({"init_images": ["???"]}, 500, "Invalid"),
                               ({"init_images": []}, 500, "number of images"), ({"latent_mask": "x"}, 501, "latent_mask")):
        status, answer = server.call("img2img", {**request, **change})
        assert status == code and text in json.dumps(answer)


def test_img2img_infotext():
    """A1111 fills only the sampler and the seed."""
    text = "a\nSteps: 9, Sampler: Euler a, Schedule type: Karras, CFG scale: 3, Seed: 1, Size: 64x64, Denoising strength: 0.4, Mask blur: 9"
    request = models.Img2ImgRequest(infotext=text)
    apply_infotext(request, options.Options())
    assert (request.steps, request.sampler_name, request.scheduler, request.seed) == (9, "Euler a", "Karras", 1)
    assert (request.prompt, request.width, request.cfg_scale, request.denoising_strength, request.mask_blur) == ("", 512, 7.0, 0.75, None)


def test_decode_picture(ref):
    from PIL import ImageOps
    fix = ref.function("modules/images.py", "fix_image", ImageOps=ImageOps, fix_png_transparency=ref.function("modules/images.py", "fix_png_transparency"))
    base = Image.effect_noise((30, 20), 60)
    turned = Image.Exif()
    turned[0x0112] = 6
    palette = base.convert("P")
    for text in (as_text(base.convert("RGB"), "JPEG", exif=turned), as_text(palette, transparency=bytes(range(256))), as_text(palette), as_text(base)):
        mine, theirs = images.decode_picture(text), fix(open_image(text))
        assert mine.mode == theirs.mode and np.array_equal(mine, theirs)
    assert images.decode_picture(as_text(base.convert("RGB"), "JPEG", exif=turned)).size == (20, 30)


def test_info_has_the_entries_of_a1111(server):
    source = (A1111 / "modules/processing.py").read_text(encoding="utf-8")
    body = source[source.index("    def js(self):"):source.index("return json.dumps(obj, default=lambda o: None)")]
    info = json.loads(server.call("txt2img", {**REQUEST, "steps": 1})[1]["info"])
    assert set(re.findall(r'^\s+"(\w+)":', body, re.M)) | {"warnings"} == set(info)


def test_save_images_and_grid(server):
    request = {**REQUEST, "steps": 1, "n_iter": 2, "save_images": True}
    for kind in ("png", "jpg"):
        status, answer = server.call("txt2img", {**request, "override_settings": {"samples_format": kind}})
        assert status == 200 and len(answer["images"]) == 3
        info = json.loads(answer["info"])
        assert info["index_of_first_image"] == 1 and len(info["infotexts"]) == 3 and info["all_seeds"] == [5, 6]
        assert open_image(answer["images"][0]).size == (128, 96) or open_image(answer["images"][0]).size == (64, 192)
    samples = sorted(p.name for p in (server.folder / "out/txt2img-images").rglob("*.*"))
    assert samples == ["00000-5.png", "00001-6.png", "00002-5.jpg", "00003-6.jpg"]
    assert len(list((server.folder / "out/txt2img-grids").rglob("*.*"))) == 2
    assert server.call("txt2img", {**request, "override_settings": {"samples_format": "../x"}})[0] == 500


@pytest.mark.parametrize("change,status,text", [
    ({"enable_hr": True, "hr_checkpoint_name": "x"}, 501, "another checkpoint"), ({"enable_hr": True, "hr_upscaler": "nope"}, 500, "nope"), ({"script_name": "x/y"}, 422, "not found"), ({"alwayson_scripts": {"ControlNet": {}}}, 422, "ControlNet"),
    ({"sampler_name": "LMS"}, 400, "Sampler not found"), ({"width": 8}, 500, "at least 64"), ({"steps": "many"}, 422, "steps"),
    ({"refiner_checkpoint": "x"}, 501, "refiner"), ({"tiling": True}, 501, "tiling"),
])
def test_errors(server, change, status, text):
    found, answer = server.call("txt2img", {**REQUEST, **change})
    assert found == status and text in json.dumps(answer)


def test_progress_and_interrupt(server):
    assert server.call("progress")[1]["progress"] == 0
    answers = []
    thread = threading.Thread(target=lambda: answers.append(server.call("txt2img", {**REQUEST, "steps": 150, "n_iter": 3})))
    thread.start()
    seen, deadline = None, time.time() + 60
    while time.time() < deadline:
        seen = server.call("progress")[1]
        if seen["current_image"] and seen["state"]["sampling_step"] >= 2:
            break
    assert server.call("progress?skip_current_image=true")[1]["current_image"] is None
    assert server.call("options")[0] == 200  # answered during a run
    assert server.call("interrupt", method="POST") == (200, {})
    thread.join(60)
    assert 0 < seen["progress"] < 1 and seen["eta_relative"] > 0
    assert seen["state"]["job_count"] == 3 and seen["state"]["sampling_steps"] == 150
    assert open_image(seen["current_image"]).size == (8, 12)
    status, answer = answers[0]
    assert status == 200 and len(answer["images"]) == 1  # the unfinished batch is returned, the others are not started
    assert json.loads(answer["info"])["all_seeds"] == [5, 6, 7]
    assert server.call("progress")[1]["state"]["job_count"] == 0
    assert len(server.call("txt2img", {**REQUEST, "steps": 1})[1]["images"]) == 1


def test_interrupt_before_the_first_step(small):  # noqa: F811
    monitor = Monitor()
    monitor.interrupted = lambda: True
    result = small.txt2img(GenerationConfig(prompt="a", width=64, height=64, steps=2, seed=3), monitor=monitor)
    assert result.images == [] and result.seeds == [3]


def test_interrupt_returns_the_last_preview(small):  # noqa: F811
    seen = []

    class Stop(Monitor):
        def interrupted(self):
            return len(seen) == 2

        def step(self, i, preview):
            seen.append(preview.clone())

    latent = {}
    small.txt2img(GenerationConfig(prompt="a", width=64, height=64, steps=5, seed=3), monitor=Stop(), record=lambda k, v: latent.update({k: v}))
    assert len(seen) == 2 and torch.equal(latent["latent"], seen[-1])


def test_lists(server):
    samplers = {x["name"]: x for x in server.call("samplers")[1]}
    assert samplers["DPM++ SDE"] == {"name": "DPM++ SDE", "aliases": ["k_dpmpp_sde"],
                                     "options": {"scheduler": "karras", "second_order": "True", "brownian_noise": "True"}}
    schedulers = {x["name"]: x for x in server.call("schedulers")[1]}
    assert schedulers["sgm_uniform"] == {"name": "sgm_uniform", "label": "SGM Uniform", "aliases": ["SGMUniform"], "default_rho": -1,
                                         "need_inner_model": True}
    assert [x["name"] for x in server.call("upscalers")[1]] == ["None", "Lanczos", "Nearest"]
    assert server.call("latent-upscale-modes")[1][0] == {"name": "Latent"}
    model, = server.call("sd-models")[1]
    assert (model["title"], model["model_name"], model["config"]) == ("tiny.safetensors", "tiny", None)
    lora, = server.call("loras")[1]
    assert lora["name"] == "style" and lora["path"].endswith("style.safetensors") and set(lora) == {"name", "alias", "path", "metadata"}
    assert server.call("refresh-loras", method="POST")[0] == 200


def test_lora_metadata(ref, tmp_path):
    from safetensors.torch import save_file
    from kyoko.engine.lora import LoraFile
    metadata = {"b": "1", "ss_tag_frequency": '{"x": {"a": 1}}', "bad": "{no", "ss_sd_model_name": "m"}
    path = tmp_path / "a.safetensors"
    save_file({"x": torch.zeros(1)}, path, metadata)
    read = ref.function("modules/sd_models.py", "read_metadata_from_safetensors", errors=None)
    mine = lora_metadata(LoraFile("a", path, metadata))
    assert mine == read(path) and list(mine)[:2] == ["ss_sd_model_name", "ss_tag_frequency"]


def test_png_info(server, reader):  # noqa: F811
    image = server.call("txt2img", {**REQUEST, "steps": 1})[1]["images"][0]
    text = open_image(image).info["parameters"]
    for data in (image, "data:image/png;base64," + image):
        answer = server.call("png-info", {"image": data})[1]
        assert answer == {"info": text, "items": {}, "parameters": reader.parse(text)}
    assert server.call("png-info", {"image": "http://127.0.0.1/x.png"})[0] == 500
    assert server.call("png-info", {"image": "????"})[0] == 500


def test_set_options(server):
    assert server.call("options")[1]["CLIP_stop_at_last_layers"] == 1
    assert server.call("options", {"CLIP_stop_at_last_layers": 2, "sd_model_checkpoint": "tiny"}) == (200, None)
    values = server.call("options")[1]
    assert values["CLIP_stop_at_last_layers"] == 2 and values["sd_model_checkpoint"] == "tiny.safetensors"
    assert json.loads((server.folder / "config.json").read_text(encoding="utf-8"))["CLIP_stop_at_last_layers"] == 2
    assert server.call("options", {"sd_model_checkpoint": "nope"})[0] == 500
    assert server.call("options", {"CLIP_stop_at_last_layers": 1})[0] == 200


def test_loaded_checkpoint_is_shown(server):
    server.service.options.data["sd_model_checkpoint"] = None
    server.service.load_selected()
    assert server.call("options")[1]["sd_model_checkpoint"] == "tiny.safetensors"


def test_other_host_names_are_refused(server):
    assert server.call("options", headers={"Host": "example.com"})[0] == 400
    assert server.call("options", headers={"Host": "localhost"})[0] == 200


def test_default_address():
    from kyoko.server.__main__ import build_parser
    args = build_parser().parse_args([])
    assert (args.host, args.port) == ("127.0.0.1", 7860)
