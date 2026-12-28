"""Sigma schedules for SDXL.

Ported from:
- AUTOMATIC1111/stable-diffusion-webui modules/sd_schedulers.py, sd_samplers_kdiffusion.py,
  sd_models.py (AGPL-3.0)
- crowsonkb/k-diffusion sampling.py, external.py (MIT)
- Stability-AI/generative-models discretizer.py (MIT)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from scipy import stats

from kyoko.config import EngineSettings


# --- alphas ---------------------------------------------------------------------------------------

def sdxl_alphas_cumprod() -> torch.Tensor:
    # float64 until the end, as sgm does
    betas = (torch.linspace(0.00085 ** 0.5, 0.0120 ** 0.5, 1000, dtype=torch.float64) ** 2).numpy()
    return torch.asarray(np.cumprod(1.0 - betas, axis=0), dtype=torch.float32)


def rescale_zero_terminal_snr(alphas_cumprod: torch.Tensor) -> torch.Tensor:
    root = alphas_cumprod.sqrt()
    first, last = root[0].clone(), root[-1].clone()
    root = root - last
    root = root * (first / (first - last))
    result = root ** 2
    result[-1] = 4.8973451890853435e-08
    return result


def model_alphas_cumprod(settings: EngineSettings, ztsnr: bool = False, device="cpu") -> torch.Tensor:
    """ztsnr: the checkpoint has a `ztsnr` key. The later math runs on `device`, as in A1111."""
    alphas = sdxl_alphas_cumprod().to(device)
    if settings.use_downcasted_alpha_bar:
        alphas = alphas.half()
    if settings.sd_noise_schedule == "Zero Terminal SNR" or ztsnr:
        alphas = rescale_zero_terminal_snr(alphas)
    return alphas


# --- sigma <-> timestep ---------------------------------------------------------------------------

def append_zero(x):
    return torch.cat([x, x.new_zeros([1])])


class DiscreteSchedule:
    """1000 model sigmas, low to high. `t` is a fractional index into them."""

    def __init__(self, alphas_cumprod: torch.Tensor, quantize: bool = False):
        self.sigmas = ((1 - alphas_cumprod) / alphas_cumprod) ** 0.5
        self.log_sigmas = self.sigmas.log()
        self.quantize = quantize

    def to(self, device):
        self.sigmas = self.sigmas.to(device)
        self.log_sigmas = self.log_sigmas.to(device)
        return self

    def get_sigmas(self, n):
        t = torch.linspace(len(self.sigmas) - 1, 0, n, device=self.sigmas.device)
        return append_zero(self.t_to_sigma(t))

    def sigma_to_t(self, sigma):
        log_sigma = sigma.log()
        dists = log_sigma - self.log_sigmas[:, None]
        if self.quantize:
            return dists.abs().argmin(dim=0).view(sigma.shape)
        low_idx = dists.ge(0).cumsum(dim=0).argmax(dim=0).clamp(max=self.log_sigmas.shape[0] - 2)
        high_idx = low_idx + 1
        low, high = self.log_sigmas[low_idx], self.log_sigmas[high_idx]
        w = ((low - log_sigma) / (low - high)).clamp(0, 1)
        return ((1 - w) * low_idx + w * high_idx).view(sigma.shape)

    def t_to_sigma(self, t):
        t = t.float()
        low_idx, high_idx, w = t.floor().long(), t.ceil().long(), t.frac()
        return ((1 - w) * self.log_sigmas[low_idx] + w * self.log_sigmas[high_idx]).exp()


# --- schedulers -----------------------------------------------------------------------------------

def karras(n, sigma_min, sigma_max, device, rho=7.0):
    ramp = torch.linspace(0, 1, n)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    return append_zero((max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho).to(device)


def exponential(n, sigma_min, sigma_max, device):
    return append_zero(torch.linspace(math.log(sigma_max), math.log(sigma_min), n, device=device).exp())


def polyexponential(n, sigma_min, sigma_max, device, rho=1.0):
    ramp = torch.linspace(1, 0, n, device=device) ** rho
    return append_zero(torch.exp(ramp * (math.log(sigma_max) - math.log(sigma_min)) + math.log(sigma_min)))


def uniform(n, sigma_min, sigma_max, model, device):
    return model.get_sigmas(n).to(device)


def _t_range(model, sigma_min, sigma_max):
    return model.sigma_to_t(torch.tensor(sigma_max)), model.sigma_to_t(torch.tensor(sigma_min))


def sgm_uniform(n, sigma_min, sigma_max, model, device):
    start, end = _t_range(model, sigma_min, sigma_max)
    sigs = [model.t_to_sigma(ts) for ts in torch.linspace(start, end, n + 1)[:-1]]
    return torch.FloatTensor(sigs + [0.0]).to(device)


def kl_optimal(n, sigma_min, sigma_max, device):
    alpha_min = torch.arctan(torch.tensor(sigma_min, device=device))
    alpha_max = torch.arctan(torch.tensor(sigma_max, device=device))
    step_indices = torch.arange(n + 1, device=device)
    return torch.tan(step_indices / n * alpha_min + (1.0 - step_indices / n) * alpha_max)


def align_your_steps(n, sigma_min, sigma_max, device):
    sigmas = [14.615, 6.315, 3.771, 2.181, 1.342, 0.862, 0.555, 0.380, 0.234, 0.113, 0.029]  # SDXL
    if n != len(sigmas):
        xs = np.linspace(0, 1, len(sigmas))
        ys = np.log(sigmas[::-1])
        sigmas = np.exp(np.interp(np.linspace(0, 1, n), xs, ys))[::-1].copy()
        sigmas = np.append(sigmas, [0.0])
    else:
        sigmas = sigmas + [0.0]
    return torch.FloatTensor(sigmas).to(device)


def simple(n, sigma_min, sigma_max, model, device):
    ss = len(model.sigmas) / n
    sigs = [float(model.sigmas[-(1 + int(x * ss))]) for x in range(n)]
    return torch.FloatTensor(sigs + [0.0]).to(device)


def normal(n, sigma_min, sigma_max, model, device):
    start, end = _t_range(model, sigma_min, sigma_max)
    sigs = [model.t_to_sigma(ts) for ts in torch.linspace(start, end, n)]
    return torch.FloatTensor(sigs + [0.0]).to(device)


def ddim(n, sigma_min, sigma_max, model, device):
    ss = max(len(model.sigmas) // n, 1)
    sigs = [float(model.sigmas[x]) for x in range(1, len(model.sigmas), ss)]
    return torch.FloatTensor(sigs[::-1] + [0.0]).to(device)


def beta(n, sigma_min, sigma_max, model, device, alpha=0.6, beta=0.6):
    curve = [stats.beta.ppf(x, alpha, beta) for x in np.linspace(1, 0, n)]
    start, end = _t_range(model, sigma_min, sigma_max)
    sigs = [model.t_to_sigma(end + x * (start - end)) for x in curve]
    return torch.FloatTensor(sigs + [0.0]).to(device)


@dataclass(frozen=True)
class Scheduler:
    name: str
    label: str
    function: Callable | None
    default_rho: float = -1
    needs_model: bool = False
    aliases: tuple[str, ...] = ()


SCHEDULERS = [
    Scheduler("automatic", "Automatic", None),
    Scheduler("uniform", "Uniform", uniform, needs_model=True),
    Scheduler("karras", "Karras", karras, default_rho=7.0),
    Scheduler("exponential", "Exponential", exponential),
    Scheduler("polyexponential", "Polyexponential", polyexponential, default_rho=1.0),
    Scheduler("sgm_uniform", "SGM Uniform", sgm_uniform, needs_model=True, aliases=("SGMUniform",)),
    Scheduler("kl_optimal", "KL Optimal", kl_optimal),
    Scheduler("align_your_steps", "Align Your Steps", align_your_steps),
    Scheduler("simple", "Simple", simple, needs_model=True),
    Scheduler("normal", "Normal", normal, needs_model=True),
    Scheduler("ddim", "DDIM", ddim, needs_model=True),
    Scheduler("beta", "Beta", beta, needs_model=True),
]
SCHEDULERS_MAP = {**{s.name: s for s in SCHEDULERS}, **{s.label: s for s in SCHEDULERS}}


# --- samplers -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SamplerInfo:
    """function: name in k-diffusion sampling.py and in engine/samplers.py."""

    label: str
    function: str
    options: dict = field(default_factory=dict)
    aliases: tuple[str, ...] = ()

    def total_steps(self, steps: int) -> int:
        """UNet calls. Prompt schedules are built for this count, not for `steps`."""
        return steps * 2 if self.options.get("second_order") else steps


SAMPLERS = [
    SamplerInfo("DPM++ 2M", "sample_dpmpp_2m", {"scheduler": "karras"}, ("k_dpmpp_2m",)),
    SamplerInfo("DPM++ SDE", "sample_dpmpp_sde", {"scheduler": "karras", "second_order": True, "brownian_noise": True}, ("k_dpmpp_sde",)),
    SamplerInfo("DPM++ 2M SDE", "sample_dpmpp_2m_sde", {"scheduler": "exponential", "brownian_noise": True}, ("k_dpmpp_2m_sde",)),
    SamplerInfo("DPM++ 2M SDE Heun", "sample_dpmpp_2m_sde", {"scheduler": "exponential", "brownian_noise": True, "solver_type": "heun"}, ("k_dpmpp_2m_sde_heun",)),
    SamplerInfo("DPM++ 2S a", "sample_dpmpp_2s_ancestral", {"scheduler": "karras", "uses_ensd": True, "second_order": True}, ("k_dpmpp_2s_a",)),
    SamplerInfo("DPM++ 3M SDE", "sample_dpmpp_3m_sde", {"scheduler": "exponential", "discard_next_to_last_sigma": True, "brownian_noise": True}, ("k_dpmpp_3m_sde",)),
    SamplerInfo("Euler a", "sample_euler_ancestral", {"uses_ensd": True}, ("k_euler_a", "k_euler_ancestral")),
    SamplerInfo("Euler", "sample_euler", {}, ("k_euler",)),
]
SAMPLERS_MAP = {s.label: s for s in SAMPLERS}


# In A1111, not ported
OTHER_SAMPLERS = ("LMS", "Heun", "DPM2", "DPM2 a", "DPM fast", "DPM adaptive", "Restart", "DDIM", "DDIM CFG++", "PLMS", "UniPC", "LCM")


def resolve_sampler(sampler_name: str | None, scheduler_name: str | None, convert_automatic=True) -> tuple[str, str]:
    """Accepts old names such as "DPM++ 2M Karras". An unknown name gives the first sampler, as in A1111.
    A sampler that only A1111 has is returned as it is, so that the caller can refuse it."""
    scheduler = SCHEDULERS_MAP.get(scheduler_name, SCHEDULERS[0])
    name = sampler_name or SAMPLERS[0].label
    for candidate in SCHEDULERS:
        for option in (candidate.label, candidate.name, *candidate.aliases):
            if name.endswith(" " + option):
                scheduler = candidate
                name = name[:-(len(option) + 1)]
                break
    if name in OTHER_SAMPLERS:
        return name, scheduler.label
    sampler = SAMPLERS_MAP.get(name, SAMPLERS[0])
    if convert_automatic and sampler.options.get("scheduler") == scheduler.name:
        scheduler = SCHEDULERS[0]
    return sampler.label, scheduler.label


def get_sigmas(model: DiscreteSchedule, sampler: SamplerInfo, scheduler_name: str, steps: int,
               settings: EngineSettings) -> torch.Tensor:
    """Sigmas for one run, high to low, ending in 0."""
    discard = sampler.options.get("discard_next_to_last_sigma", False) or settings.always_discard_next_to_last_sigma
    steps += 1 if discard else 0

    if (scheduler_name or "Automatic") == "Automatic":
        scheduler_name = sampler.options.get("scheduler")
    scheduler = SCHEDULERS_MAP.get(scheduler_name)

    if scheduler is None or scheduler.function is None:
        sigmas = model.get_sigmas(steps)
    else:
        if settings.use_old_karras_scheduler_sigmas:
            sigma_min, sigma_max = 0.1, 10
        else:
            sigma_min, sigma_max = model.sigmas[0].item(), model.sigmas[-1].item()

        kwargs = {"sigma_min": settings.sigma_min or sigma_min, "sigma_max": settings.sigma_max or sigma_max}
        if scheduler.default_rho != -1 and settings.rho != 0:
            kwargs["rho"] = settings.rho
        if scheduler.needs_model:
            kwargs["model"] = model
        if scheduler.name == "beta":
            kwargs["alpha"], kwargs["beta"] = settings.beta_dist_alpha, settings.beta_dist_beta

        sigmas = scheduler.function(n=steps, device=torch.device("cpu"), **kwargs)

    if discard:
        sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])

    return sigmas.cpu()
