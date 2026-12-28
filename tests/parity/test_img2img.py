"""img2img and inpainting against A1111's StableDiffusionProcessingImg2Img."""

import hashlib
import logging
import types
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw, ImageOps

from conftest import A1111, _load
from kyoko.config import EngineSettings, GenerationConfig, HiresConfig, Img2ImgConfig
from kyoko.engine import img2img, infotext, pipeline
from kyoko.engine.pipeline import GenerationError
from test_hires import FakeDenoiser, a1111_images, a1111_txt2img, picture, spandrel  # noqa: F401
from test_pipeline import small  # noqa: F401
from test_samplers import a1111_sampler  # noqa: F401


# --- masks ----------------------------------------------------------------------------------------

# The first 8 digits of the SHA-256 of what cv2.GaussianBlur() of OpenCV 4.11.0 gives for blur 1 to 64. OpenCV is not a dependency.
OPENCV = (
    "2de95d32dd671f0269378bb48d9a06497a5c6a62d8129f067dcab4fd9c812ede23ed8f5512dbdc7f088d0a87181692772a7822433c7bff8de9e1d56e0de1f919"
    "109c9d8437393770b8867235cca0a3b75ef53260004f780ebeaf9b414ff5730380d1bdd4b1e2e6148634d539f91d4cf774af755403f9004274123edab1d9751c"
    "16b4207c8f3a741fdf02811d7edb212935a00b34060fc93e5e07ff3edca0118b0d6c84baaeb3808150bffe0b5f164b158a76476eafcfc65d65007ade4422fc6c"
    "29f6ddda9c93d6765d9aa0fde38ad4464bf074a81ad0334c4cc03242f0f77e2e1f9860cd784198b03e1c832edc805a2befd1dbafeffff1b928c6eb05e6327a96")


@pytest.mark.parametrize("blur", range(1, 65))
def test_blur(blur):
    n = np.arange(97 * 131 * 3, dtype=np.int64)
    pixels = ((n * n * 7 + n * 13 + blur) % 251).astype(np.uint8).reshape(97, 131, 3)
    pixels[20:50], pixels[60:70] = 255, 0
    size, digest = 2 * int(2.5 * blur + 0.5) + 1, hashlib.sha256()
    for image in (pixels, pixels[:, :, 0], pixels[:3, :, 0]):
        for axis in (1, 0):
            digest.update(img2img.gaussian_blur(image, size, blur, axis).tobytes())
    assert digest.hexdigest()[:8] == OPENCV[blur * 8 - 8:blur * 8]


@pytest.fixture(scope="module")
def masking(_a1111):
    return _load("modules.masking", A1111 / "modules/masking.py")


def mask_of(width, height, *boxes, soft=False):
    mask = Image.new("L", (width, height))
    for i, box in enumerate(boxes):
        ImageDraw.Draw(mask).ellipse(box, fill=255 - i * 90 if soft else 255)
    return mask


def test_regions(masking):
    boxes = [(0, 0, 9, 9), (30, 20, 50, 70), (90, 60, 99, 79), (0, 30, 99, 40), (45, 0, 47, 79), (0, 0, 99, 79)]
    for box in boxes:
        mask = Image.new("L", (100, 80))
        ImageDraw.Draw(mask).rectangle(box, fill=1)
        for pad in (0, 5, 32, 256):
            region = img2img.crop_region(mask, pad)
            assert region == masking.get_crop_region_v2(mask, pad)
            for size in ((64, 64), (128, 64), (64, 200), (1024, 1000)):
                assert img2img.expand_crop_region(region, *size, 100, 80) == masking.expand_crop_region(region, *size, 100, 80)
    assert img2img.crop_region(Image.new("L", (9, 9))) is None


def test_fill(masking):
    image = picture(90, 70)
    for mask in (mask_of(90, 70, (10, 10, 50, 60)), mask_of(90, 70, (10, 10, 50, 60), (40, 5, 80, 30), soft=True), Image.new("L", (90, 70), 255)):
        assert np.array_equal(img2img.fill(image, mask), masking.fill(image, mask))


# --- requests -------------------------------------------------------------------------------------

@pytest.fixture
def a1111_img2img(ref, a1111_txt2img, a1111_images, masking):  # noqa: F811
    """run(config, settings, seeded) -> (images, p). seeded: the noise of the VAE encoder from the seed of each image."""
    functions = {name: ref.function("modules/processing.py", name, images=a1111_images, Image=Image)
                 for name in ("create_binary_mask", "uncrop")}
    overlay = ref.function("modules/processing.py", "apply_overlay", uncrop=functions["uncrop"])
    a1111_images.flatten = ref.function("modules/images.py", "flatten", Image=Image)

    def blur(pixels, size, sigma):  # test_blur compares it with OpenCV
        axis = 1 if size[1] == 1 else 0
        return img2img.gaussian_blur(pixels, max(size), sigma, axis)

    comments = []
    cls = ref.function(
        "modules/processing.py", "StableDiffusionProcessingImg2Img", **a1111_txt2img.scope, ImageOps=ImageOps, masking=masking, logging=logging,
        cv2=types.SimpleNamespace(GaussianBlur=blur), model_hijack=types.SimpleNamespace(comments=comments),
        create_binary_mask=functions["create_binary_mask"],
        create_random_tensors=ref.function("modules/processing.py", "create_random_tensors", rng=ref.rng))
    base = cls.__mro__[1]
    model, encode = a1111_txt2img.model, a1111_txt2img.model.encode_first_stage
    model.cond_stage_key = "txt"

    def make(c, settings):
        comments.clear()
        options = {"img2img_fix_steps": False, "initial_noise_multiplier": 1.0, "img2img_background_color": "#ffffff", **settings}
        run.overlay = options.pop("overlay_inpaint", True)
        ref.reset(no_dpmpp_sde_batch_determinism=False, sd_vae_encode_method="Full", img2img_color_correction=False, save_init_img=False,
                  enable_upscale_progressbar=False, **options)
        for name in ("overlay_images", "color_corrections", "paste_to"):
            setattr(base, name, None)
        i = c.img2img
        return cls(**{name: getattr(c, name) for name in a1111_txt2img.fields if hasattr(c, name)}, init_images=list(i.images),
                **{name: getattr(i, name) for name in Img2ImgConfig.__dataclass_fields__ if name != "images"})

    def process(p, c, seeded=True):
        """The parts of process_images() that matter here. c: where the seeds are."""
        seeds = iter([c.seed + (n if c.subseed_strength == 0 else 0) for n in range(c.batch_size)])

        def first_stage(x):
            assert x.shape[0] == 1
            if seeded:
                torch.manual_seed(next(seeds))
            return encode(x)

        model.encode_first_stage = first_stage
        with torch.no_grad():
            a1111_txt2img.start(p, c)
            if p.batch_size < len(p.seeds):
                p.seeds, p.subseeds = p.seeds[:p.batch_size], p.subseeds[:p.batch_size]
            p.rng = a1111_txt2img.new_rng(p, c)
            latents = p.sample(None, None, p.seeds, p.subseeds, p.subseed_strength, p.all_prompts)
            images = pipeline.to_images(torch.stack(list(a1111_txt2img.decode(None, latents))))
        overlays = p.overlay_images if run.overlay and p.overlay_images else [None] * len(images)
        p.comments = list(comments)
        return [overlay(image, p.paste_to, x)[0] for image, x in zip(images, overlays)]

    def run(c, settings, seeded=True):
        p = make(c, settings)
        return process(p, c, seeded), p

    run.make, run.process, run.images = make, process, a1111_images
    return run


BASE = GenerationConfig(prompt="a", negative_prompt="n", width=64, height=96, steps=8, seed=5, subseed=9, batch_size=2, sampler_name="Euler a")
IMAGE = picture(80, 100)
MASK = mask_of(80, 100, (20, 30, 50, 60))
CORNER = mask_of(80, 100, (0, 70, 30, 99), (60, 60, 90, 90), soft=True)
RGBA = picture(80, 100, 1).convert("RGBA")
RGBA.putalpha(CORNER)
CASES = {
    "plain": {},
    "strength 0": {"denoising_strength": 0.0},
    "strength 1": {"denoising_strength": 1.0, "resize_mode": 1},
    "resize and fill": {"resize_mode": 2, "denoising_strength": 0.4},
    "latent resize": {"resize_mode": 3, "denoising_strength": 0.5},
    "transparent": {"images": (RGBA,)},
    "two images": {"images": (IMAGE, picture(50, 90, 2))},
    "whole, fill": {"mask": MASK, "inpaint_full_res": False},
    "whole, original": {"mask": CORNER, "inpaint_full_res": False, "inpainting_fill": 1, "mask_blur_x": 0, "mask_blur_y": 0},
    "whole, noise": {"mask": MASK, "inpaint_full_res": False, "inpainting_fill": 2, "resize_mode": 1},
    "whole, nothing": {"mask": MASK, "inpaint_full_res": False, "inpainting_fill": 3, "resize_mode": 2, "inpainting_mask_invert": True},
    "whole, latent resize": {"images": (picture(64, 96),), "mask": mask_of(64, 96, (9, 9, 40, 50)), "inpaint_full_res": False, "resize_mode": 3},
    "only masked": {"mask": MASK, "inpainting_fill": 1, "inpaint_full_res_padding": 8},
    "only masked, fill": {"mask": MASK, "mask_blur_x": 1, "mask_blur_y": 7},
    "only masked, corner": {"mask": CORNER, "inpainting_fill": 2, "inpaint_full_res_padding": 32, "mask_round": False},
    "only masked, nothing": {"mask": MASK, "inpainting_fill": 3, "resize_mode": 3},
    "alpha mask": {"mask": RGBA, "inpainting_fill": 1},
    "alpha mask, soft": {"mask": RGBA, "inpainting_fill": 1, "mask_round": False, "inpaint_full_res": False},
    "empty mask": {"mask": Image.new("L", (80, 100)), "resize_mode": 1},
    "empty mask, whole": {"mask": Image.new("RGB", (80, 100)), "inpaint_full_res": False},
    "mask of another size": {"mask": MASK.resize((64, 96)), "inpaint_full_res": False, "inpainting_fill": 1},
    "size not a multiple of 8": {"mask": MASK, "inpaint_full_res": False, "inpainting_fill": 1, "width": 77, "height": 99},
    "two images and a mask": {"images": (IMAGE, picture(80, 100, 2)), "mask": MASK, "inpainting_fill": 0},
}
VARIANTS = {
    "default": ({}, {}),
    "options": ({"img2img_extra_noise": 0.05, "initial_noise_multiplier": 1.1, "img2img_fix_steps": True, "img2img_background_color": "#102030",
                 "upscaler_for_img2img": "tiny"}, {"sampler_name": "DPM++ 2M SDE", "subseed_strength": 0.3, "steps": 4}),
    "no overlay": ({"overlay_inpaint": False, "eta_noise_seed_delta": 3}, {"sampler_name": "DPM++ 2M", "scheduler": "Karras"}),
}


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("case", CASES)
def test_img2img(a1111_img2img, a1111_images, small, monkeypatch, case, variant):  # noqa: F811
    settings, change = VARIANTS[variant]
    settings = {"randn_source": "CPU", **settings}
    size = {k: v for k, v in CASES[case].items() if k in ("width", "height")}
    config = replace(BASE, **change, **size, img2img=Img2ImgConfig(**{"images": (IMAGE,), **{k: v for k, v in CASES[case].items() if k not in size}}))
    if (case, variant) == ("strength 0", "options"):  # no steps to do: A1111 fails with SDE samplers, ours changes nothing
        with pytest.raises(RuntimeError, match="min()"):
            a1111_img2img(config, settings)
        settings["upscaler_for_img2img"] = None
        assert len(small.generate(config, EngineSettings(**settings)).images) == 2
        return
    theirs, p = a1111_img2img(config, settings)

    FakeDenoiser.made.clear()
    monkeypatch.setattr(pipeline, "CFGDenoiser", FakeDenoiser)
    monkeypatch.setattr(small, "upscalers", a1111_images.library)
    state = torch.get_rng_state()
    result = small.generate(config, EngineSettings(**settings))
    assert torch.equal(torch.get_rng_state(), state)
    assert len(result.images) == len(theirs) == p.batch_size
    for mine, their in zip(result.images, theirs):
        assert np.std(mine) > 1 and mine.mode == their.mode and np.array_equal(mine, their)
    assert result.warnings == p.comments

    values = {k: infotext.number(v) if isinstance(v, float) else v for k, v in p.extra_generation_params.items() if v is not None}
    extra = {k: infotext.number(v) if isinstance(v, float) else v for k, v in result.extra.items()}
    assert list(extra.items()) == list(values.items())


def test_same_request_twice(a1111_img2img, small, monkeypatch):  # noqa: F811
    """Without seeding its VAE encoder, the second run of A1111 gives our image."""
    monkeypatch.setattr(pipeline, "CFGDenoiser", FakeDenoiser)
    for change in ({}, {"mask": MASK}):
        config = replace(BASE, batch_size=1, img2img=Img2ImgConfig((IMAGE,), **change))
        torch.manual_seed(77)
        a1111_img2img(config, {"randn_source": "CPU"}, seeded=False)
        (theirs,), _ = a1111_img2img(config, {"randn_source": "CPU"}, seeded=False)
        assert np.array_equal(small.generate(config).images[0], theirs)


def test_with_the_real_parts(small):  # noqa: F811
    config = replace(BASE, batch_size=2, n_iter=2, steps=4, img2img=Img2ImgConfig((IMAGE,), mask=MASK, denoising_strength=0.5))

    class Count(pipeline.Monitor):
        passes, steps = 0, 0

        def pass_started(self, steps):
            self.steps = steps

        def pass_done(self):
            self.passes += 1

    monitor = Count()
    result = small.generate(config, monitor=monitor)
    assert (len(result.images), monitor.passes, monitor.steps) == (4, 2, 3)
    assert all(x.size == IMAGE.size for x in result.images)
    changed = np.any(np.array(result.images[0]) != np.array(IMAGE), axis=2)
    assert changed[45, 35] and not changed[:10].any() and not changed[80:].any()
    # an image does not depend on its place in the request
    alone = small.generate(replace(config, batch_size=1, n_iter=1, seed=7, sampler_name="Euler a")).images[0]
    assert np.abs(np.array(alone).astype(int) - np.array(result.images[2])).max() <= 1  # batch size changes the last bits of the UNet
    assert "Denoising strength: 0.5" in result.infotexts[0] and "Inpaint area: Only masked, Masked area padding: 0, Masked content: fill" in result.infotexts[0]

    fewer = small.generate(replace(config, batch_size=3, n_iter=1, img2img=Img2ImgConfig((IMAGE, IMAGE))))
    assert len(fewer.images) == 2
    for change, text in (({"images": ()}, "number of images"), ({"images": (IMAGE,) * 3}, "number of images"), ({"denoising_strength": 1.5}, "between 0 and 1"),
                         ({"resize_mode": 4}, "resize_mode"), ({"mask_blur_x": -1}, "mask_blur")):
        with pytest.raises(GenerationError, match=text):
            small.generate(replace(config, img2img=Img2ImgConfig(**{"images": (IMAGE,), **change})))
    with pytest.raises(GenerationError, match="only for txt2img"):
        small.generate(replace(config, hires=HiresConfig()))
    with pytest.raises(GenerationError, match="nope"):
        small.generate(config, EngineSettings(upscaler_for_img2img="nope"))
