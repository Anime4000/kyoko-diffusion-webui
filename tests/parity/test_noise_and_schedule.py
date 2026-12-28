import sys
from functools import partial

import numpy as np
import pytest
import torch

from conftest import REFS
from kyoko.config import EngineSettings
from kyoko.engine import rng, rng_philox, schedule

SHAPE = (4, 32, 24)


@pytest.mark.parametrize("source", ["CPU", "NV"])
@pytest.mark.parametrize("extra", [
    {},
    {"subseeds": [7, 8], "subseed_strength": 0.3},
    {"seed_resize_from_h": 320, "seed_resize_from_w": 128},
    {"seed_resize_from_h": 128, "seed_resize_from_w": 320, "subseeds": [7], "subseed_strength": 0.5},
])
@pytest.mark.parametrize("ensd", [0, 31337])
def test_noise(ref, source, extra, ensd):
    options = {"randn_source": source, "eta_noise_seed_delta": ensd}
    ref.reset(**options)
    seeds = [1234, 4294967293]
    mine = rng.ImageRNG(SHAPE, seeds, EngineSettings(**options), **extra)
    theirs = ref.rng.ImageRNG(SHAPE, seeds, **extra)
    for _ in range(3):
        assert torch.equal(mine.next(), theirs.next())


def test_philox_expected():
    """Values from the A1111 docstring: torch.randn on CUDA with seed 0."""
    expected = [[-0.92466259, -0.42534415, -2.6438457, 0.14518388],
                [-0.12086647, -0.57972564, -0.62285122, -0.32838709],
                [-1.07454231, -0.36314407, -1.67105067, 2.26550497]]
    assert np.allclose(rng_philox.Generator(0).randn((3, 4)), expected, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_noise(ref, monkeypatch):
    ref.reset(randn_source="GPU")
    device = torch.device("cuda")
    monkeypatch.setattr(ref.rng.devices, "device", device)
    monkeypatch.setattr(ref.rng.shared, "device", device)
    mine = rng.ImageRNG(SHAPE, [1234], EngineSettings(randn_source="GPU"), device=device)
    theirs = ref.rng.ImageRNG(SHAPE, [1234])
    for _ in range(3):
        assert torch.equal(mine.next(), theirs.next())


def test_alphas():
    if not (REFS / "generative-models").exists():
        pytest.skip("Run: python scripts/fetch_refs.py")
    source = (REFS / "generative-models/sgm/modules/diffusionmodules/util.py").read_text(encoding="utf-8")
    start = source.index("def make_beta_schedule")
    scope = {"torch": torch}
    exec(source[start:source.index("def extract_into_tensor")], scope)
    betas = scope["make_beta_schedule"]("linear", 1000, linear_start=0.00085, linear_end=0.0120)
    expected = torch.asarray(np.cumprod(1.0 - betas, axis=0), dtype=torch.float32)
    assert torch.equal(schedule.sdxl_alphas_cumprod(), expected)


def test_ztsnr(ref):
    theirs = ref.function("modules/sd_models.py", "rescale_zero_terminal_snr_abar")
    alphas = schedule.sdxl_alphas_cumprod()
    assert torch.equal(schedule.rescale_zero_terminal_snr(alphas.clone()), theirs(alphas.clone()))


@pytest.mark.parametrize("ztsnr", [False, True])
@pytest.mark.parametrize("label", [s.label for s in schedule.SCHEDULERS if s.function])
def test_schedulers(ref, kdiff, label, ztsnr):
    alphas = schedule.model_alphas_cumprod(EngineSettings(), ztsnr)
    mine = schedule.DiscreteSchedule(alphas)
    theirs = kdiff.external.DiscreteEpsDDPMDenoiser(None, alphas, quantize=False)
    assert torch.equal(mine.sigmas, theirs.sigmas)

    a, b = schedule.SCHEDULERS_MAP[label], kdiff.schedulers.schedulers_map[label]
    assert (a.name, a.default_rho, a.needs_model) == (b.name, b.default_rho, b.need_inner_model)
    low, high = mine.sigmas[0].item(), mine.sigmas[-1].item()
    for n in (1, 2, 11, 20, 28, 50):
        if n == 1 and label == "Beta":
            continue
        common = {"n": n, "sigma_min": low, "sigma_max": high, "device": torch.device("cpu")}
        x = a.function(**common, **({"model": mine} if a.needs_model else {}))
        y = b.function(**common, **({"inner_model": theirs} if b.need_inner_model else {}))
        assert torch.equal(x, y), n


@pytest.mark.parametrize("quantize", [False, True])
def test_sigma_to_t(kdiff, quantize):
    alphas = schedule.sdxl_alphas_cumprod()
    mine = schedule.DiscreteSchedule(alphas, quantize)
    theirs = kdiff.external.DiscreteEpsDDPMDenoiser(None, alphas, quantize=quantize)
    sigma = torch.tensor([0.01, 0.03, 0.5, 3.0, 14.6, 20.0])
    assert torch.equal(mine.sigma_to_t(sigma), theirs.sigma_to_t(sigma))


@pytest.mark.parametrize("options", [
    {}, {"rho": 5.0}, {"sigma_min": 0.1, "sigma_max": 12.0},
    {"always_discard_next_to_last_sigma": True}, {"use_old_karras_scheduler_sigmas": True},
])
def test_get_sigmas(ref, kdiff, options):
    """Runs A1111's KDiffusionSampler.get_sigmas against ours for every sampler and scheduler."""
    import ast
    import types

    from conftest import A1111

    tree = ast.parse((A1111 / "modules/sd_samplers_kdiffusion.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KDiffusionSampler")
    method = next(n for n in cls.body if getattr(n, "name", "") == "get_sigmas")
    table = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "samplers_k_diffusion")
    scope = {"torch": torch, "opts": ref.opts, "sd_schedulers": kdiff.schedulers, "devices": sys.modules["modules.devices"],
             "sd_samplers_extra": types.SimpleNamespace(restart_sampler="restart")}
    exec(compile(ast.Module([table, method], []), "a1111", "exec"), scope)
    config = {label: (function, opts) for label, function, _, opts in scope["samplers_k_diffusion"]}

    ref.reset(**options)
    alphas = schedule.sdxl_alphas_cumprod()
    mine = schedule.DiscreteSchedule(alphas)
    theirs = kdiff.external.DiscreteEpsDDPMDenoiser(None, alphas, quantize=False)

    for sampler in schedule.SAMPLERS:
        assert (sampler.function, sampler.options) == config[sampler.label]
        this = types.SimpleNamespace(config=types.SimpleNamespace(options=sampler.options), model_wrap=theirs)
        for scheduler in schedule.SCHEDULERS:
            p = types.SimpleNamespace(is_hr_pass=False, scheduler=scheduler.label, extra_generation_params={}, sampler_noise_scheduler_override=None)
            expected = scope["get_sigmas"](this, p, 20)
            actual = schedule.get_sigmas(mine, sampler, scheduler.label, 20, EngineSettings(**options))
            assert torch.equal(actual, expected), (sampler.label, scheduler.label)


def test_settings_defaults(ref):
    defaults = {**ref.option_defaults(), **ref.wildcard_defaults()}
    assert (EngineSettings().randn_source, defaults["randn_source"]) == ("CPU", "GPU")  # the only difference, on purpose
    for name, value in EngineSettings(randn_source="GPU").__dict__.items():
        assert name in defaults, name
        assert defaults[name] == value, name
