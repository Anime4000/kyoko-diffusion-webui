"""From noisy latent and prompts to a denoised latent: UNet call, eps or v wrapper, guidance.

Ported from:
- AUTOMATIC1111/stable-diffusion-webui modules/sd_samplers_cfg_denoiser.py, sd_hijack_unet.py (AGPL-3.0)
- crowsonkb/k-diffusion external.py (MIT)
"""

from __future__ import annotations

import contextlib

import torch

from kyoko.config import EngineSettings, ThresholdConfig
from kyoko.engine.dynthres import combine
from kyoko.engine.schedule import DiscreteSchedule
from kyoko.prompt.parser import reconstruct_cond_batch, reconstruct_multicond_batch


def autocast(dtype: torch.dtype, device: torch.device):
    if dtype == torch.float32 or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=dtype)


class UNetRunner:
    """Every input is cast to the UNet dtype, the timestep too: float16 rounds 998.3 to 998.5."""

    def __init__(self, unet):
        self.unet = unet

    def __call__(self, x, t, cond):
        dtype = self.unet.dtype
        with autocast(dtype, x.device):
            return self.unet(x.to(dtype), t.to(dtype), cond["crossattn"].to(dtype), cond["vector"].to(dtype))


class ModelDenoiser:
    """model(x, t, cond) returns eps or v. Calling this returns the denoised latent."""

    def __init__(self, model, schedule: DiscreteSchedule, v_prediction: bool = False):
        self.model = model
        self.schedule = schedule
        self.v_prediction = v_prediction

    def __call__(self, x, sigma, cond):
        t = self.schedule.sigma_to_t(sigma)
        sigma = sigma[:, None, None, None]
        c_in = 1 / (sigma ** 2 + 1.0) ** 0.5
        if self.v_prediction:
            c_skip = 1.0 / (sigma ** 2 + 1.0)
            c_out = -sigma / (sigma ** 2 + 1.0) ** 0.5
            return self.model(x * c_in, t, cond) * c_out + x * c_skip
        return x + self.model(x * c_in, t, cond) * -sigma


def _cat(a, b):
    return {key: torch.cat([a[key], b[key]]) for key in a}


def _slice(cond, a, b):
    return {key: value[a:b] for key, value in cond.items()}


class CFGDenoiser:
    """Classifier-free guidance for one sampling run. Counts its own calls: `step` selects the
    prompt schedule entry.

    cond: parser.get_multicond_learned_conditioning(), uncond: parser.get_learned_conditioning().
    total_steps: SamplerInfo.total_steps(steps).
    empty_prompt: crossattn of "", only needed for settings.pad_cond_uncond.
    blend: for inpainting, puts the original latent into the denoised one where it must not change.
    threshold: dynamic thresholding in place of plain guidance.
    """

    def __init__(self, model, cond, uncond, cfg_scale: float, settings: EngineSettings, total_steps: int,
                 empty_prompt: torch.Tensor | None = None, blend=None, threshold: ThresholdConfig | None = None):
        self.model = model
        self.cond = cond
        self.uncond = uncond
        self.cfg_scale = cfg_scale
        self.settings = settings
        self.total_steps = total_steps
        self.empty_prompt = empty_prompt
        self.blend = blend
        self.threshold = threshold
        self.step = 0
        self.last_cond = None  # denoised without guidance: A1111 shows it as the preview and returns it on interrupt
        self.infotext: dict[str, object] = {}

    def _skip_uncond(self, sigma) -> bool:
        s = self.settings
        if s.skip_early_cond != 0.0 and self.step / self.total_steps <= s.skip_early_cond:
            self.infotext["Skip Early CFG"] = s.skip_early_cond
            return True
        if (self.step % 2 or s.s_min_uncond_all) and s.s_min_uncond > 0 and sigma[0] < s.s_min_uncond:
            self.infotext["NGMS"] = s.s_min_uncond
            if s.s_min_uncond_all:
                self.infotext["NGMS all steps"] = True
            return True
        return False

    def _pad(self, cond, uncond):
        """Same length for both, if one of the padding options is on."""
        a, b = cond["crossattn"], uncond["crossattn"]
        if a.shape[1] == b.shape[1]:
            return cond, uncond

        if self.settings.pad_cond_uncond_v0:
            self.infotext["Pad conds v0"] = True
            if b.shape[1] < a.shape[1]:
                b = torch.hstack([b, b[:, -1:].repeat([1, a.shape[1] - b.shape[1], 1])])
            else:
                b = b[:, :a.shape[1]]
        elif self.settings.pad_cond_uncond:
            empty = self.empty_prompt
            repeats = (a.shape[1] - b.shape[1]) // empty.shape[1]
            if repeats:
                self.infotext["Pad conds"] = True
            if repeats < 0:
                a = torch.cat([a, empty.repeat((a.shape[0], -repeats, 1))], dim=1)
            elif repeats > 0:
                b = torch.cat([b, empty.repeat((b.shape[0], repeats, 1))], dim=1)
        return {**cond, "crossattn": a}, {**uncond, "crossattn": b}

    def _run(self, x, sigma, cond, batch_size):
        """The model on parts of at most batch_size."""
        out = torch.zeros_like(x)
        for a in range(0, x.shape[0], batch_size):
            b = min(a + batch_size, x.shape[0])
            out[a:b] = self.model(x[a:b], sigma[a:b], _slice(cond, a, b))
        return out

    def __call__(self, x, sigma):
        # conds_list: for each image a list of (index in cond, weight), one entry per AND part
        conds_list, cond = reconstruct_multicond_batch(self.cond, self.step)
        uncond = reconstruct_cond_batch(self.uncond, self.step)
        images = len(conds_list)
        count = cond["crossattn"].shape[0]

        # order: every cond, then every uncond
        source = torch.tensor([i for i, conds in enumerate(conds_list) for _ in conds], device=x.device)
        x_in, sigma_in = x[source], sigma[source]
        skip_uncond = self._skip_uncond(sigma)
        cond, uncond = self._pad(cond, uncond)
        together = self.settings.batch_cond_uncond

        if skip_uncond:
            out = self.model(x_in, sigma_in, cond) if together else self._run(x_in, sigma_in, cond, images)
        elif cond["crossattn"].shape[1] == uncond["crossattn"].shape[1]:
            x_in, sigma_in, both = torch.cat([x_in, x]), torch.cat([sigma_in, sigma]), _cat(cond, uncond)
            out = self.model(x_in, sigma_in, both) if together else self._run(x_in, sigma_in, both, images)
        else:
            out = torch.cat([
                self._run(x_in, sigma_in, cond, images * 2 if together else images),
                self.model(x, sigma, uncond),
            ])

        self.last_cond = out[[conds[0][0] for conds in conds_list]]
        if skip_uncond:
            # the first cond of each image takes the place of uncond
            out_uncond = self.last_cond
            scale = 1.0
        else:
            out_uncond = out[count:]
            scale = self.cfg_scale

        if self.threshold:
            weights = torch.tensor([[weight for _, weight in conds] for conds in conds_list], device=x.device)
            denoised = combine(self.threshold, out[:count], out_uncond, scale, weights, self.step, self.total_steps)
        else:
            denoised = torch.clone(out_uncond)
            for i, conds in enumerate(conds_list):
                for index, weight in conds:
                    denoised[i] += (out[index] - out_uncond[i]) * (weight * scale)

        if self.blend:
            denoised = self.blend(denoised)
        self.step += 1
        return denoised
