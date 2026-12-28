import contextlib
import sys
import types

import pytest
import torch

from conftest import A1111, _load, _stub, randomize
from kyoko.config import EngineSettings
from kyoko.engine import schedule
from kyoko.engine.denoiser import CFGDenoiser, ModelDenoiser, UNetRunner
from kyoko.engine.unet import UNet
from kyoko.prompt import parser
from test_unet import SMALL, reference

WIDTH = 6


class FakeText:
    """Conditioning that depends on the prompt. 77 tokens for every 20 characters."""

    def encode(self, text):
        g = torch.Generator().manual_seed(sum(ord(c) * (i + 1) for i, c in enumerate(text)))
        return torch.randn(77 * (1 + len(text) // 20), WIDTH, generator=g), torch.randn(3, generator=g)

    def get_learned_conditioning(self, texts):
        # all schedule entries of a prompt have the length of the longest, as in a real batch
        encoded = [self.encode(text) for text in texts]
        length = max(len(c) for c, _ in encoded)
        return {"crossattn": torch.stack([c.repeat(length // len(c) + 1, 1)[:length] for c, _ in encoded]),
                "vector": torch.stack([v for _, v in encoded])}


class FakeUNet:
    """Depends on every input. Records what it was called with."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, t, cond):
        c, y = cond["crossattn"], cond["vector"]
        self.calls.append((x.clone(), t.clone(), c.clone(), y.clone()))
        a = (c.mean(dim=(1, 2)) + y.sum(dim=1))[:, None, None, None]
        return torch.sin(x * 1.7 + a) * 0.8 + torch.cos(t / 100)[:, None, None, None] * x.flip(3)

    apply_model = __call__


@pytest.fixture(scope="module")
def a1111_denoiser(_a1111, kdiff):
    params = lambda name, *fields: type(name, (), {"__init__": lambda self, *values: self.__dict__.update(zip(fields, values))})
    package = sys.modules["modules"]
    package.script_callbacks = _stub(
        "modules.script_callbacks",
        CFGDenoiserParams=params("CFGDenoiserParams", "x", "image_cond", "sigma", "step", "steps", "text_cond", "text_uncond", "denoiser"),
        CFGDenoisedParams=params("CFGDenoisedParams", "x"), AfterCFGCallbackParams=params("AfterCFGCallbackParams", "x"),
        cfg_denoiser_callback=lambda p: None, cfg_denoised_callback=lambda p: None, cfg_after_cfg_callback=lambda p: None)
    package.sd_samplers_common = _stub(
        "modules.sd_samplers_common", InterruptedException=RuntimeError,
        apply_refiner=lambda denoiser, sigma: False, store_latent=lambda x: None)
    shared = sys.modules["modules.shared"]
    shared.state = types.SimpleNamespace(interrupted=False, skipped=False, sampling_step=0, sampling_steps=0)
    return _load("modules.sd_samplers_cfg_denoiser", A1111 / "modules/sd_samplers_cfg_denoiser.py")


def run_both(ref, kdiff, module, prompts, negatives, options, v=False, steps=12, cfg=7.0, inpaint=False):
    settings = EngineSettings(**options)
    ref.reset(live_preview_content="Prompt", **options)
    text = FakeText()
    cond = parser.get_multicond_learned_conditioning(text, prompts, steps)
    uncond = parser.get_learned_conditioning(text, negatives, steps)
    empty = text.get_learned_conditioning([""])["crossattn"]
    alphas = schedule.sdxl_alphas_cumprod()
    original, change = (torch.rand(n, 4, 8, 6, generator=torch.Generator().manual_seed(n)) for n in (len(prompts), 1))
    change = change[0]
    keep = 1 - change

    fake = FakeUNet()
    mine = CFGDenoiser(ModelDenoiser(fake, schedule.DiscreteSchedule(alphas), v), cond, uncond, cfg, settings, steps, empty,
                       (lambda x: x * change + original * keep) if inpaint else None)

    their_fake = FakeUNet()
    their_fake.alphas_cumprod = alphas
    wrapper = (kdiff.external.CompVisVDenoiser if v else kdiff.external.CompVisDenoiser)(their_fake)
    module.shared.sd_model = types.SimpleNamespace(
        is_sdxl=True, cond_stage_key="txt", cond_stage_model_empty_prompt=empty,
        model=types.SimpleNamespace(conditioning_key="crossattn"))
    cls = type("Denoiser", (module.CFGDenoiser,), {"inner_model": property(lambda self: wrapper)})
    theirs = cls(types.SimpleNamespace())
    theirs.p = types.SimpleNamespace(extra_generation_params={}, scripts=None)
    theirs.total_steps = steps
    if inpaint:
        theirs.mask, theirs.nmask, theirs.init_latent = keep, change, original

    x = torch.randn(len(prompts), 4, 8, 6, generator=torch.Generator().manual_seed(0)) * 14
    image_cond = torch.zeros(len(prompts), 5, 1, 1)
    flags = set()
    for sigma in schedule.DiscreteSchedule(alphas).get_sigmas(steps)[:-1]:
        sigma = sigma * torch.ones(len(prompts))
        a = mine(x, sigma)
        b = theirs(x, sigma, uncond=uncond, cond=cond, cond_scale=cfg, s_min_uncond=settings.s_min_uncond, image_cond=image_cond)
        assert a.dtype == b.dtype == torch.float32
        assert torch.equal(a, b)
        flags |= {name for name, on in (("Pad conds", theirs.padded_cond_uncond), ("Pad conds v0", theirs.padded_cond_uncond_v0)) if on}
        x = x * 0.7 + a * 0.3

    assert len(fake.calls) == len(their_fake.calls)
    for call, their_call in zip(fake.calls, their_fake.calls):
        assert all(torch.equal(p, q) for p, q in zip(call, their_call))
    expected = {**theirs.p.extra_generation_params, **{flag: True for flag in flags}}
    assert mine.infotext == expected
    return fake.calls, expected


LONG = "a very long prompt, that needs two chunks"
PROMPTS = {
    "one": (["cat"], [""]),
    "batch": (["cat", "dog", "bird"], ["", "low", ""]),
    "and": (["cat AND dog :0.6 AND bird :-0.3"], ["low"]),
    "and batch": (["cat AND dog", "bird"], ["low", ""]),
    "schedule": (["a [cat:dog:0.5]", "[red|blue] hat"], ["[low:bad:3]", ""]),
    "long cond": ([LONG], ["low"]),
    "long uncond": (["cat"], [LONG]),
    "long batch": ([LONG + " AND cat", "bird"], ["low", ""]),
}


@pytest.mark.parametrize("v", [False, True])
@pytest.mark.parametrize("name", PROMPTS)
@pytest.mark.parametrize("options", [
    {}, {"batch_cond_uncond": False}, {"s_min_uncond": 3.0}, {"s_min_uncond": 3.0, "s_min_uncond_all": True},
    {"skip_early_cond": 0.3}, {"skip_early_cond": 0.3, "batch_cond_uncond": False},
    {"pad_cond_uncond": True}, {"pad_cond_uncond_v0": True}, {"pad_cond_uncond": True, "s_min_uncond": 3.0},
])
def test_cfg(ref, kdiff, a1111_denoiser, name, options, v):
    run_both(ref, kdiff, a1111_denoiser, *PROMPTS[name], options, v)


def test_cases_are_reached(ref, kdiff, a1111_denoiser):
    """The inputs above really take the different paths."""
    run = lambda name, options: run_both(ref, kdiff, a1111_denoiser, *PROMPTS[name], options)
    calls, _ = run("one", {})
    assert [len(c[0]) for c in calls] == [2] * 12
    calls, _ = run("long cond", {})
    assert [c[2].shape[1] for c in calls[:2]] == [77 * 3, 77]  # separate calls, no padding
    assert "NGMS" in run("one", {"s_min_uncond": 3.0})[1]
    assert "Skip Early CFG" in run("one", {"skip_early_cond": 0.3})[1]
    assert "Pad conds" in run("long cond", {"pad_cond_uncond": True})[1]
    assert "Pad conds v0" in run("long uncond", {"pad_cond_uncond_v0": True})[1]


def test_and_long_parts_batches(ref, kdiff, a1111_denoiser):
    """More AND parts than fit in one call when the lengths differ."""
    run_both(ref, kdiff, a1111_denoiser, [LONG + " AND cat AND dog AND bird AND fish"], ["low"], {})


@pytest.mark.parametrize("device, dtype", [
    ("cpu", torch.float32),
    pytest.param("cuda", torch.float16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
])
def test_unet_runner(ref, sgm, monkeypatch, device, dtype):
    """Casts against sd_hijack_unet.apply_model around sgm's OpenAIWrapper."""
    from importlib import import_module

    wrapper = import_module("sgm.modules.diffusionmodules.wrappers").OpenAIWrapper
    their_unet = randomize(reference(sgm, SMALL)).to(device, dtype)
    unet = UNet(SMALL).eval().to(device, dtype)
    unet.load_state_dict(their_unet.state_dict())

    context = lambda: torch.autocast("cuda") if dtype == torch.float16 else contextlib.nullcontext()
    devices = types.SimpleNamespace(dtype_unet=dtype, unet_needs_upcast=False, autocast=context)
    apply_model = ref.function("modules/sd_hijack_unet.py", "apply_model", torch=torch, devices=devices)
    original = sgm.openaimodel.timestep_embedding
    monkeypatch.setattr(sgm.openaimodel, "timestep_embedding", lambda *args, **kw: original(*args, **kw).to(dtype))

    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 4, 16, 16, generator=g).to(device)
    t = torch.tensor([998.3, 261.374], device=device)
    cond = {"crossattn": torch.randn(2, 77, SMALL.context_dim, generator=g).to(device),
            "vector": torch.randn(2, SMALL.adm_in_channels, generator=g).to(device)}
    with torch.no_grad():
        mine = UNetRunner(unet)(x, t, cond)
        theirs = apply_model(wrapper.forward, wrapper(their_unet), x, t, dict(cond))
    assert mine.dtype == theirs.dtype == dtype
    assert torch.equal(mine, theirs)


def test_inpaint(ref, kdiff, a1111_denoiser):
    """The original latent is blended in after guidance, on every step."""
    run_both(ref, kdiff, a1111_denoiser, ["a [b:c:0.5]", "d"], ["", "n"], {}, inpaint=True)
