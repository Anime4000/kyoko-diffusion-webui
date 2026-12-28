"""The sampling loops.

model(x, sigma) returns the denoised latent, sigma has one value per image. sigmas stay on the CPU in
float32. noise(sigma, sigma_next) returns the noise of one step.

Ported from:
- crowsonkb/k-diffusion sampling.py (MIT)
- AUTOMATIC1111/stable-diffusion-webui modules/sd_samplers_kdiffusion.py, sd_samplers_common.py
  (AGPL-3.0): options, start latent, noise sources
"""

from __future__ import annotations

from typing import Callable

import torch

from kyoko.config import EngineSettings
from kyoko.engine.brownian import BrownianNoise
from kyoko.engine.rng import ImageRNG
from kyoko.engine.schedule import SamplerInfo


def _ignore(i, x, denoised):
    pass


def get_ancestral_step(sigma_from, sigma_to, eta=1.0):
    """Returns the sigma to step down to and the amount of noise to add."""
    if not eta:
        return sigma_to, 0.0
    sigma_up = min(sigma_to, eta * (sigma_to ** 2 * (sigma_from ** 2 - sigma_to ** 2) / sigma_from ** 2) ** 0.5)
    sigma_down = (sigma_to ** 2 - sigma_up ** 2) ** 0.5
    return sigma_down, sigma_up


def _sigma(t):
    return t.neg().exp()


def _t(sigma):
    return sigma.log().neg()


def sample_euler(model, x, sigmas, noise, on_step=_ignore, s_churn=0.0, s_tmin=0.0, s_tmax=float("inf"), s_noise=1.0):
    s_in = x.new_ones([x.shape[0]])
    for i in range(len(sigmas) - 1):
        gamma = min(s_churn / (len(sigmas) - 1), 2 ** 0.5 - 1) if s_tmin <= sigmas[i] <= s_tmax else 0.0
        eps = noise(sigmas[i], sigmas[i + 1]) * s_noise  # drawn on every step, used or not
        sigma_hat = sigmas[i] * (gamma + 1)
        if gamma > 0:
            x = x + eps * (sigma_hat ** 2 - sigmas[i] ** 2) ** 0.5
        denoised = model(x, sigma_hat * s_in)
        d = (x - denoised) / sigma_hat
        on_step(i, x, denoised)
        x = x + d * (sigmas[i + 1] - sigma_hat)
    return x


def sample_euler_ancestral(model, x, sigmas, noise, on_step=_ignore, eta=1.0):
    s_in = x.new_ones([x.shape[0]])
    for i in range(len(sigmas) - 1):
        denoised = model(x, sigmas[i] * s_in)
        sigma_down, sigma_up = get_ancestral_step(sigmas[i], sigmas[i + 1], eta=eta)
        on_step(i, x, denoised)
        d = (x - denoised) / sigmas[i]
        x = x + d * (sigma_down - sigmas[i])
        if sigmas[i + 1] > 0:
            x = x + noise(sigmas[i], sigmas[i + 1]) * 1.0 * sigma_up
    return x


def sample_dpmpp_2s_ancestral(model, x, sigmas, noise, on_step=_ignore, eta=1.0, s_noise=1.0):
    s_in = x.new_ones([x.shape[0]])
    for i in range(len(sigmas) - 1):
        denoised = model(x, sigmas[i] * s_in)
        sigma_down, sigma_up = get_ancestral_step(sigmas[i], sigmas[i + 1], eta=eta)
        on_step(i, x, denoised)
        if sigma_down == 0:
            d = (x - denoised) / sigmas[i]
            x = x + d * (sigma_down - sigmas[i])
        else:
            t, t_next = _t(sigmas[i]), _t(sigma_down)
            r = 1 / 2
            h = t_next - t
            s = t + r * h
            x_2 = (_sigma(s) / _sigma(t)) * x - (-h * r).expm1() * denoised
            denoised_2 = model(x_2, _sigma(s) * s_in)
            x = (_sigma(t_next) / _sigma(t)) * x - (-h).expm1() * denoised_2
        if sigmas[i + 1] > 0:
            x = x + noise(sigmas[i], sigmas[i + 1]) * s_noise * sigma_up
    return x


def sample_dpmpp_sde(model, x, sigmas, noise, on_step=_ignore, eta=1.0, s_noise=1.0, r=1 / 2):
    s_in = x.new_ones([x.shape[0]])
    for i in range(len(sigmas) - 1):
        denoised = model(x, sigmas[i] * s_in)
        on_step(i, x, denoised)
        if sigmas[i + 1] == 0:
            d = (x - denoised) / sigmas[i]
            x = x + d * (sigmas[i + 1] - sigmas[i])
        else:
            t, t_next = _t(sigmas[i]), _t(sigmas[i + 1])
            h = t_next - t
            s = t + h * r
            fac = 1 / (2 * r)

            # step 1
            sd, su = get_ancestral_step(_sigma(t), _sigma(s), eta)
            s_ = _t(sd)
            x_2 = (_sigma(s_) / _sigma(t)) * x - (t - s_).expm1() * denoised
            x_2 = x_2 + noise(_sigma(t), _sigma(s)) * s_noise * su
            denoised_2 = model(x_2, _sigma(s) * s_in)

            # step 2
            sd, su = get_ancestral_step(_sigma(t), _sigma(t_next), eta)
            t_next_ = _t(sd)
            denoised_d = (1 - fac) * denoised + fac * denoised_2
            x = (_sigma(t_next_) / _sigma(t)) * x - (t - t_next_).expm1() * denoised_d
            x = x + noise(_sigma(t), _sigma(t_next)) * s_noise * su
    return x


def sample_dpmpp_2m(model, x, sigmas, noise, on_step=_ignore):
    s_in = x.new_ones([x.shape[0]])
    old_denoised = None
    for i in range(len(sigmas) - 1):
        denoised = model(x, sigmas[i] * s_in)
        on_step(i, x, denoised)
        t, t_next = _t(sigmas[i]), _t(sigmas[i + 1])
        h = t_next - t
        if old_denoised is None or sigmas[i + 1] == 0:
            x = (_sigma(t_next) / _sigma(t)) * x - (-h).expm1() * denoised
        else:
            h_last = t - _t(sigmas[i - 1])
            r = h_last / h
            denoised_d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
            x = (_sigma(t_next) / _sigma(t)) * x - (-h).expm1() * denoised_d
        old_denoised = denoised
    return x


def sample_dpmpp_2m_sde(model, x, sigmas, noise, on_step=_ignore, eta=1.0, s_noise=1.0, solver_type="midpoint"):
    s_in = x.new_ones([x.shape[0]])
    old_denoised = None
    h_last = None
    for i in range(len(sigmas) - 1):
        denoised = model(x, sigmas[i] * s_in)
        on_step(i, x, denoised)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            t, s = -sigmas[i].log(), -sigmas[i + 1].log()
            h = s - t
            eta_h = eta * h

            x = sigmas[i + 1] / sigmas[i] * (-eta_h).exp() * x + (-h - eta_h).expm1().neg() * denoised

            if old_denoised is not None:
                r = h_last / h
                if solver_type == "heun":
                    x = x + ((-h - eta_h).expm1().neg() / (-h - eta_h) + 1) * (1 / r) * (denoised - old_denoised)
                else:
                    x = x + 0.5 * (-h - eta_h).expm1().neg() * (1 / r) * (denoised - old_denoised)

            if eta:
                x = x + noise(sigmas[i], sigmas[i + 1]) * sigmas[i + 1] * (-2 * eta_h).expm1().neg().sqrt() * s_noise

            h_last = h
        old_denoised = denoised
    return x


def sample_dpmpp_3m_sde(model, x, sigmas, noise, on_step=_ignore, eta=1.0, s_noise=1.0):
    s_in = x.new_ones([x.shape[0]])
    denoised_1, denoised_2 = None, None
    h_1, h_2 = None, None
    for i in range(len(sigmas) - 1):
        denoised = model(x, sigmas[i] * s_in)
        on_step(i, x, denoised)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            t, s = -sigmas[i].log(), -sigmas[i + 1].log()
            h = s - t
            h_eta = h * (eta + 1)

            x = torch.exp(-h_eta) * x + (-h_eta).expm1().neg() * denoised

            if h_2 is not None:
                r0 = h_1 / h
                r1 = h_2 / h
                d1_0 = (denoised - denoised_1) / r0
                d1_1 = (denoised_1 - denoised_2) / r1
                d1 = d1_0 + (d1_0 - d1_1) * r0 / (r0 + r1)
                d2 = (d1_0 - d1_1) / (r0 + r1)
                phi_2 = h_eta.neg().expm1() / h_eta + 1
                phi_3 = phi_2 / h_eta - 0.5
                x = x + phi_2 * d1 - phi_3 * d2
            elif h_1 is not None:
                r = h_1 / h
                d = (denoised - denoised_1) / r
                phi_2 = h_eta.neg().expm1() / h_eta + 1
                x = x + phi_2 * d

            if eta:
                x = x + noise(sigmas[i], sigmas[i + 1]) * sigmas[i + 1] * (-2 * h * eta).expm1().neg().sqrt() * s_noise

            h_1, h_2 = h, h_1
        denoised_1, denoised_2 = denoised, denoised_1
    return x


FUNCTIONS = {f.__name__: f for f in (
    sample_euler, sample_euler_ancestral, sample_dpmpp_2s_ancestral, sample_dpmpp_sde,
    sample_dpmpp_2m, sample_dpmpp_2m_sde, sample_dpmpp_3m_sde,
)}

# Settings each function takes. A1111 does not pass s_noise to Euler a.
_CHURN = ("s_churn", "s_tmin", "s_tmax", "s_noise")
OPTIONS = {
    "sample_euler": _CHURN,
    "sample_euler_ancestral": ("eta",),
    "sample_dpmpp_2s_ancestral": ("eta", "s_noise"),
    "sample_dpmpp_sde": ("eta", "s_noise"),
    "sample_dpmpp_2m": (),
    "sample_dpmpp_2m_sde": ("eta", "s_noise"),
    "sample_dpmpp_3m_sde": ("eta", "s_noise"),
}


def start_latent(noise: torch.Tensor, sigmas: torch.Tensor, settings: EngineSettings) -> torch.Tensor:
    if settings.sgm_noise_multiplier:
        return noise * torch.sqrt(1.0 + sigmas[0] ** 2.0)
    return noise * sigmas[0]


def _launch(model, x, rng: ImageRNG, sigmas, all_sigmas, sampler: SamplerInfo, settings: EngineSettings, on_step: Callable):
    """sigmas: those of the steps to do. all_sigmas: with the steps img2img leaves out."""
    if len(sigmas) < 2:  # img2img without denoising
        return x
    if sampler.options.get("brownian_noise"):
        noise = BrownianNoise(x, all_sigmas, rng.seeds, settings)
    else:
        def noise(sigma, sigma_next):
            return rng.next()

    values = {"eta": settings.eta_ancestral, "s_churn": settings.s_churn, "s_tmin": settings.s_tmin,
              "s_tmax": settings.s_tmax or float("inf"), "s_noise": settings.s_noise}
    kwargs = {name: values[name] for name in OPTIONS[sampler.function]}
    if "solver_type" in sampler.options:
        kwargs["solver_type"] = sampler.options["solver_type"]
    return FUNCTIONS[sampler.function](model, x, sigmas, noise, on_step, **kwargs)


@torch.no_grad()
def sample(model, rng: ImageRNG, sigmas: torch.Tensor, sampler: SamplerInfo, settings: EngineSettings,
           on_step: Callable = _ignore) -> torch.Tensor:
    """One txt2img run. Takes the start noise from rng, which must be unused."""
    x = start_latent(rng.next(), sigmas, settings)
    return _launch(model, x, rng, sigmas, sigmas, sampler, settings, on_step)


def img2img_steps(steps: int, denoising_strength: float, fixed: bool) -> tuple[int, int]:
    """(steps of the schedule, steps to do). fixed: do exactly `steps`, as Hires fix does."""
    strength = min(denoising_strength, 0.999)
    if fixed:
        return int(steps / strength) if denoising_strength > 0 else 0, steps
    return steps, int(strength * steps) + 1


@torch.no_grad()
def sample_img2img(model, latent: torch.Tensor, noise: torch.Tensor, rng: ImageRNG, sigmas: torch.Tensor, steps: tuple[int, int],
                   sampler: SamplerInfo, settings: EngineSettings, on_step: Callable = _ignore) -> torch.Tensor:
    """steps: from img2img_steps(). sigmas: of the whole schedule. rng: for the noise after the start noise."""
    part = sigmas[steps[0] - steps[1]:]
    x = latent + noise * part[0]
    if settings.img2img_extra_noise > 0:
        x += noise * settings.img2img_extra_noise
    return _launch(model, x, rng, part, sigmas, sampler, settings, on_step)
