import inspect
import sys
import types

import pytest
import torch

from kyoko.config import EngineSettings
from kyoko.engine import rng, samplers, schedule
from kyoko.engine.brownian import BrownianTree

SHAPE = (4, 16, 12)
SEEDS = [1234, 4294967293]


def fake_denoised(x, sigma):
    """Not linear, and close to a real denoiser: near x for a low sigma, near an image for a high one."""
    s = sigma[:, None, None, None]
    return (x + s ** 2 * torch.tanh(x.flip(3) * 0.9 + 0.1)) / (1 + s ** 2)


@pytest.fixture
def a1111_sampler(ref, kdiff, monkeypatch):
    """A1111's KDiffusionSampler around k-diffusion, with torchsde noise replaced as A1111 does."""
    import torchsde._brownian.brownian_interval as interval

    devices, shared = sys.modules["modules.devices"], sys.modules["modules.shared"]
    monkeypatch.setattr(interval, "_randn", lambda size, dtype, device, seed: ref.rng.randn_local(seed, size).to(device=device, dtype=dtype))
    monkeypatch.setattr(kdiff.sampling, "torch", torch)  # initialize() replaces it
    shared.sd_model = types.SimpleNamespace(is_sdxl=True, model=types.SimpleNamespace())

    common = types.SimpleNamespace()
    scope = dict(torch=torch, inspect=inspect, k_diffusion=kdiff, shared=shared, opts=ref.opts, devices=devices,
                 state=types.SimpleNamespace(), sd_schedulers=kdiff.schedulers, sd_samplers_common=common)
    file = "modules/sd_samplers_common.py"
    common.setup_img2img_steps = ref.function(file, "setup_img2img_steps", **scope)
    scope.update(ExtraNoiseParams=lambda noise, x, xi: types.SimpleNamespace(noise=noise), extra_noise_callback=lambda params: None)
    common.TorchHijack = ref.function(file, "TorchHijack", **scope)
    scope["InterruptedException"] = type("InterruptedException", (BaseException,), {})
    common.Sampler = ref.function(file, "Sampler", TorchHijack=common.TorchHijack, SamplerData=None, **scope)
    shared.total_tqdm = types.SimpleNamespace(update=lambda: None)

    source = (ref.function.__globals__["A1111"] / "modules/sd_samplers_kdiffusion.py").read_text(encoding="utf-8")
    start = source.index("sampler_extra_params = {")
    exec(source[start:source.index("}", start) + 1], scope)

    def make(info):
        """What create_sampler() returns."""
        wrap = kdiff.external.DiscreteEpsDDPMDenoiser(None, schedule.sdxl_alphas_cumprod(), quantize=False)

        class Denoiser:
            inner_model = wrap
            padded_cond_uncond = padded_cond_uncond_v0 = False

            def __init__(self, sampler):
                self.calls = 0
                self.mask = None

            def __call__(self, x, sigma, **kwargs):
                self.calls += 1
                denoised = fake_denoised(x, sigma)
                if self.mask is not None:  # as apply_blend(), which test_denoiser.py runs
                    denoised = denoised * self.nmask + self.init_latent * self.mask
                return denoised

        cls = ref.function("modules/sd_samplers_kdiffusion.py", "KDiffusionSampler", CFGDenoiserKDiffusion=Denoiser, **scope)
        sampler = cls(info.function, None)
        sampler.config = types.SimpleNamespace(options=info.options, total_steps=info.total_steps)
        return sampler

    def run(info, settings, device, steps, scheduler="Automatic"):
        ref.reset(no_dpmpp_sde_batch_determinism=False, img2img_fix_steps=False, **settings)
        sampler = make(info)
        noise = ref.rng.ImageRNG(SHAPE, SEEDS)
        # processing.py: values from the options unless the request sets them
        p = types.SimpleNamespace(rng=noise, steps=steps, eta=None, cfg_scale=7, is_hr_pass=False, scheduler=scheduler,
                                  sampler_noise_scheduler_override=None, extra_generation_params={}, all_seeds=SEEDS,
                                  iteration=0, batch_size=len(SEEDS), s_min_uncond=0.0,
                                  **{name: getattr(ref.opts, name) for name in ("s_churn", "s_tmin", "s_noise")},
                                  s_tmax=ref.opts.s_tmax or float("inf"))
        result = sampler.sample(p, noise.next(), None, None)
        run.infotext = p.extra_generation_params
        return result, sampler.model_wrap_cfg.calls

    run.make = make
    return run


def run_mine(info, options, device, steps, on_step=samplers._ignore):
    settings = EngineSettings(**options)
    model = schedule.DiscreteSchedule(schedule.sdxl_alphas_cumprod())
    calls = []

    def denoiser(x, sigma):
        calls.append(sigma)
        return fake_denoised(x, sigma)

    sigmas = schedule.get_sigmas(model, info, "Automatic", steps, settings)
    noise = rng.ImageRNG(SHAPE, SEEDS, settings, device)
    return samplers.sample(denoiser, noise, sigmas, info, settings, on_step), len(calls)


def check(a1111_sampler, label, options, device="cpu", steps=20):
    info = schedule.SAMPLERS_MAP[label]
    mine, my_calls = run_mine(info, options, device, steps)
    theirs, their_calls = a1111_sampler(info, options, device, steps)
    assert my_calls == their_calls
    assert mine.dtype == theirs.dtype == torch.float32
    assert torch.isfinite(mine).all() and mine.std() > 0.1
    assert torch.equal(mine, theirs)


LABELS = [s.label for s in schedule.SAMPLERS]


@pytest.mark.parametrize("label", LABELS)
@pytest.mark.parametrize("options", [
    {"randn_source": "CPU"},
    {"randn_source": "NV"},
    {"randn_source": "CPU", "eta_ancestral": 0.0},
    {"randn_source": "CPU", "eta_ancestral": 0.6, "s_noise": 1.03},
    {"randn_source": "CPU", "s_churn": 5.0, "s_tmin": 0.5, "s_tmax": 8.0},
    {"randn_source": "CPU", "sgm_noise_multiplier": True, "eta_noise_seed_delta": 31337},
    {"randn_source": "CPU", "always_discard_next_to_last_sigma": True},
], ids=lambda o: "-".join(map(str, o.values())))
def test_sampler(a1111_sampler, label, options):
    check(a1111_sampler, label, options)


@pytest.mark.parametrize("label", LABELS)
@pytest.mark.parametrize("steps", [1, 2, 3, 30])
def test_step_counts(a1111_sampler, label, steps):
    if steps == 1 and label in ("DPM++ 2M SDE", "DPM++ 2M SDE Heun", "DPM++ 3M SDE"):
        # k-diffusion reads a variable it never set. Ours returns the denoised latent.
        info = schedule.SAMPLERS_MAP[label]
        with pytest.raises(UnboundLocalError):
            a1111_sampler(info, {"randn_source": "CPU"}, "cpu", 1)
        assert torch.isfinite(run_mine(info, {"randn_source": "CPU"}, "cpu", 1)[0]).all()
        return
    check(a1111_sampler, label, {"randn_source": "CPU"}, steps=steps)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("label", LABELS)
def test_sampler_gpu(ref, a1111_sampler, monkeypatch, label):
    device = torch.device("cuda")
    monkeypatch.setattr(sys.modules["modules.devices"], "device", device)
    monkeypatch.setattr(sys.modules["modules.shared"], "device", device)
    check(a1111_sampler, label, {}, device)


def test_brownian_tree(ref, monkeypatch):
    """Many queries, out of order and overlapping, against torchsde."""
    import torchsde
    import torchsde._brownian.brownian_interval as interval

    ref.reset(randn_source="CPU")
    monkeypatch.setattr(interval, "_randn", lambda size, dtype, device, seed: ref.rng.randn_local(seed, size).to(device=device, dtype=dtype))
    low, high = 0.0291675, 14.614646
    mine = BrownianTree((4, 4), 77, low, high, EngineSettings(randn_source="CPU"), "cpu", torch.float32)
    theirs = torchsde.BrownianTree(low, torch.zeros(4, 4), high, entropy=77)
    generator = torch.Generator().manual_seed(0)
    for _ in range(150):
        ta, tb = sorted((torch.rand(2, generator=generator) * (high - low) + low).tolist())
        assert torch.equal(mine(ta, tb), theirs(ta, tb))
    assert torch.equal(mine(low, high), theirs(low, high))


def test_batch_equals_single():
    """An image does not depend on the others in its batch."""
    settings = EngineSettings(randn_source="CPU")
    model = schedule.DiscreteSchedule(schedule.sdxl_alphas_cumprod())
    for info in schedule.SAMPLERS:
        sigmas = schedule.get_sigmas(model, info, "Automatic", 8, settings)
        batch = samplers.sample(fake_denoised, rng.ImageRNG(SHAPE, SEEDS, settings), sigmas, info, settings)
        for i, seed in enumerate(SEEDS):
            single = samplers.sample(fake_denoised, rng.ImageRNG(SHAPE, [seed], settings), sigmas, info, settings)
            assert torch.allclose(batch[i], single[0], atol=1e-5), info.label


def test_on_step():
    steps = []
    run_mine(schedule.SAMPLERS_MAP["Euler a"], {"randn_source": "CPU"}, "cpu", 5, lambda i, x, denoised: steps.append(i))
    assert steps == [0, 1, 2, 3, 4]
