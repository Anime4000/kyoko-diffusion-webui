"""Ultimate SD upscale against the original script, which runs on A1111's StableDiffusionProcessingImg2Img."""

import math
import sys
import types
from dataclasses import replace
from enum import Enum

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import REFS, _stub
from kyoko.config import EngineSettings, GenerationConfig, Img2ImgConfig, ThresholdConfig, UltimateConfig
from kyoko.engine import infotext, pipeline, ultimate
from kyoko.engine.pipeline import GenerationError, Monitor
from test_hires import FakeDenoiser, a1111_images, a1111_txt2img, picture, spandrel  # noqa: F401
from test_img2img import a1111_img2img, masking  # noqa: F401
from test_pipeline import small  # noqa: F401
from test_samplers import a1111_sampler  # noqa: F401

FOLDER = REFS / "ultimate-upscale-for-automatic1111"
ARGUMENTS = ("tile_width", "tile_height", "mask_blur", "padding", "seams_fix_width", "seams_fix_denoise", "seams_fix_padding", "upscaler",
             "save_upscaled_image", "redraw_mode", "save_seams_fix_image", "seams_fix_mask_blur", "seams_fix_type", "target_size_type",
             "custom_width", "custom_height", "custom_scale")


@pytest.fixture
def original(ref, a1111_img2img, monkeypatch):  # noqa: F811
    """run(config, settings) -> (images, sizes and entries of the final text, tile sizes, job_count)"""
    path = FOLDER / "scripts/ultimate-upscale.py"
    if not path.exists():
        pytest.skip("Run: python scripts/fetch_refs.py")
    images, runs = a1111_img2img.images, []
    images.save_image = None
    upscalers = images.resize_image.__globals__["shared"].sd_upscalers
    state = types.SimpleNamespace(interrupted=False, begin=lambda: None, end=lambda: None, job_count=0)

    class Processed:
        def __init__(self, p, found, seed=None, info=""):
            self.images, self.info = found, info

        def infotext(self, p, index):
            return p.width, p.height, dict(p.extra_generation_params)

    def process_images(p):
        runs.append((p.width, p.height))
        return Processed(p, a1111_img2img.process(p, p))

    scope = {"math": math, "Enum": Enum, "Image": Image, "gr": None, "images": images, "state": state, "opts": ref.opts,
             "devices": types.SimpleNamespace(torch_gc=lambda: None), "scripts": types.SimpleNamespace(Script=object),
             "shared": types.SimpleNamespace(sd_upscalers=upscalers), "Processed": Processed, "StableDiffusionProcessing": object,
             "processing": types.SimpleNamespace(process_images=process_images, fix_seed=lambda p: None)}
    from PIL import ImageDraw, ImageOps
    scope.update(ImageDraw=ImageDraw, ImageOps=ImageOps)
    source = path.read_text(encoding="utf-8")
    exec(compile(source[source.index("elem_id_prefix ="):], str(path), "exec"), scope)

    def run(c, settings):
        runs.clear()
        p = a1111_img2img.make(c, settings)
        p.seed, p.subseed = c.seed, c.subseed
        u = {**vars(c.ultimate), "save_upscaled_image": False, "save_seams_fix_image": False,
             "upscaler": [x.name for x in upscalers].index(c.ultimate.upscaler)}
        found = scope["Script"]().run(p, None, *(u[name] for name in ARGUMENTS))
        return found.images, found.info, list(runs), state.job_count

    run.scope = scope
    return run


BASE = GenerationConfig(prompt="a", negative_prompt="n", width=192, height=128, steps=4, seed=5, subseed=9, batch_size=2, n_iter=2, sampler_name="Euler a",
                        img2img=Img2ImgConfig((picture(90, 70),), denoising_strength=0.5))
CASES = {
    "linear": {"tile_width": 64, "padding": 16, "upscaler": "tiny"},
    "chess": {"tile_width": 64, "tile_height": 96, "redraw_mode": 1, "mask_blur": 0, "padding": 0, "upscaler": "Lanczos"},
    "scale": {"tile_height": 128, "tile_width": 0, "target_size_type": 2, "custom_scale": 1.5, "upscaler": "Nearest"},
    "custom size, band pass": {"tile_width": 96, "target_size_type": 1, "custom_width": 256, "custom_height": 192, "seams_fix_type": 1},
    "half tile": {"tile_width": 96, "tile_height": 64, "seams_fix_type": 2, "seams_fix_denoise": 0.3, "redraw_mode": 1},
    "intersections": {"tile_width": 64, "seams_fix_type": 3, "seams_fix_padding": 8, "seams_fix_mask_blur": 2},
    "only seams": {"tile_width": 64, "redraw_mode": 2, "seams_fix_type": 1, "seams_fix_width": 32},
    "only enlarge": {"redraw_mode": 2, "upscaler": "tiny"},
}


@pytest.mark.parametrize("settings,change", [({}, {}), ({"img2img_background_color": "#203040"}, {"sampler_name": "DPM++ 2M SDE", "subseed_strength": 0.2})],
                         ids=("plain", "options"))
@pytest.mark.parametrize("case", CASES)
def test_ultimate(original, a1111_images, small, monkeypatch, case, settings, change):  # noqa: F811
    settings = {"randn_source": "CPU", **settings}
    config = replace(BASE, **change, ultimate=UltimateConfig(**CASES[case]))
    if settings.get("img2img_background_color"):
        image = picture(90, 70, 3).convert("RGBA")
        image.putalpha(picture(90, 70, 4, "L"))
        config = replace(config, img2img=replace(config.img2img, images=(image,)))
    theirs, info, runs, count = original(config, settings)

    monkeypatch.setattr(pipeline, "CFGDenoiser", FakeDenoiser)
    monkeypatch.setattr(small, "upscalers", a1111_images.library)
    sizes, generate = [], small._generate

    def spy(c, *args):
        sizes.append((c.width, c.height))
        return generate(c, *args)

    monkeypatch.setattr(small, "_generate", spy)
    result = small.generate(config, EngineSettings(**settings))
    assert sizes == runs and len(runs) == count == ultimate.count_tiles(config.ultimate, result.images[0].size)
    assert len(result.images) == len(theirs) == len(result.infotexts)
    for mine, their in zip(result.images, theirs):
        assert np.std(mine) > 1 and np.array_equal(mine, their)
    assert any("narrow" in x for x in result.warnings) == (config.ultimate.seams_fix_type == 1)
    if info:
        width, height, extra = info
        assert result.images[-1].size == (width, height) and f"Size: {width}x{height}" in result.infotexts[-1]
        extra = {k: infotext.number(v) if isinstance(v, float) else v for k, v in extra.items() if v is not None}
        assert result.extra == extra and list(result.extra) == list(extra)


def test_scale_factors(original):
    for target in range(1, 40):
        script = original.scope["USDUpscaler"].__new__(original.scope["USDUpscaler"])
        script.scale_factor = target
        script.get_factors()
        theirs = [x for _, x in script.scales]
        assert ultimate.scale_factors(target) == [x for x in theirs if x], target


def test_with_the_real_parts(small):  # noqa: F811
    class Count(Monitor):
        done, limit = 0, 99

        def interrupted(self):
            return self.done >= self.limit

        def pass_done(self):
            self.done += 1

    config = replace(BASE, steps=2, seed=-1, dynamic_thresholding=ThresholdConfig(), ultimate=UltimateConfig(tile_width=64, padding=0, seams_fix_type=2))
    monitor = Count()
    result = small.generate(config, monitor=monitor)
    assert monitor.done == ultimate.count_tiles(config.ultimate, (192, 128)) == 13
    assert [x.size for x in result.images] == [(192, 128)] * 2 and result.seeds[0] >= 0
    assert "Mimic scale: 7" in result.infotexts[0] and "Ultimate SD upscale tile_width: 64" in result.infotexts[0]
    monitor = Count()
    monitor.limit = 2
    assert len(small.generate(config, monitor=monitor).images) == 2 and monitor.done == 2

    for change, text in (({"tile_width": 0}, "at least 64"), ({"upscaler": "nope"}, "nope"), ({"redraw_mode": 5}, "unknown"),
                         ({"seams_fix_type": 1, "seams_fix_width": 8}, "band pass"), ({"target_size_type": 1, "custom_width": 8}, "target size")):
        with pytest.raises(GenerationError, match=text):
            small.generate(replace(config, ultimate=UltimateConfig(**change)))
    with pytest.raises(GenerationError, match="only for img2img"):
        small.generate(replace(config, img2img=None))
    with pytest.raises(GenerationError, match="'x' is not one of"):
        small.generate(replace(config, dynamic_thresholding=ThresholdConfig(cfg_mode="x")))
