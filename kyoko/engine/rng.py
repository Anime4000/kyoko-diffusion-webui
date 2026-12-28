"""Starting noise and per-step noise.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/rng.py (AGPL-3.0).
Changes: settings and device are arguments, and the global torch seed is never touched.

Sources: GPU = torch on the target device (A1111 default), CPU = torch on CPU,
NV = CUDA noise emulated in numpy, close to GPU noise without a GPU.
"""

from __future__ import annotations

import torch

from kyoko.config import EngineSettings
from kyoko.engine import rng_philox


def create_generator(seed: int, settings: EngineSettings, device: torch.device):
    if settings.randn_source == "NV":
        return rng_philox.Generator(seed)
    source = torch.device("cpu") if settings.randn_source == "CPU" or device.type == "mps" else device
    return torch.Generator(source).manual_seed(int(seed))


def randn(shape, generator, device: torch.device) -> torch.Tensor:
    if isinstance(generator, rng_philox.Generator):
        return torch.asarray(generator.randn(shape), device=device)
    return torch.randn(shape, device=generator.device, generator=generator).to(device)


def slerp(val, low, high):
    low_norm = low / torch.norm(low, dim=1, keepdim=True)
    high_norm = high / torch.norm(high, dim=1, keepdim=True)
    dot = (low_norm * high_norm).sum(1)

    if dot.mean() > 0.9995:
        return low * val + high * (1 - val)

    omega = torch.acos(dot)
    so = torch.sin(omega)
    return (torch.sin((1.0 - val) * omega) / so).unsqueeze(1) * low + (torch.sin(val * omega) / so).unsqueeze(1) * high


class ImageRNG:
    """One generator per image, so a batch gives the same images as separate runs.

    The first next() is the starting latent. Later calls are the noise samplers ask for.
    """

    def __init__(self, shape, seeds, settings: EngineSettings, device="cpu", subseeds=None,
                 subseed_strength=0.0, seed_resize_from_h=0, seed_resize_from_w=0):
        self.shape = tuple(map(int, shape))
        self.seeds = seeds
        self.settings = settings
        self.device = torch.device(device)
        self.subseeds = subseeds
        self.subseed_strength = subseed_strength
        self.seed_resize_from_h = seed_resize_from_h
        self.seed_resize_from_w = seed_resize_from_w
        self.generators = [self._generator(seed) for seed in seeds]
        self.is_first = True

    def _generator(self, seed):
        return create_generator(seed, self.settings, self.device)

    def _randn(self, shape, generator):
        return randn(shape, generator, self.device)

    def first(self):
        resized = self.seed_resize_from_h > 0 and self.seed_resize_from_w > 0
        noise_shape = (
            (self.shape[0], int(self.seed_resize_from_h) // 8, int(self.seed_resize_from_w // 8))
            if resized else self.shape
        )

        xs = []
        for i, (seed, generator) in enumerate(zip(self.seeds, self.generators)):
            subnoise = None
            if self.subseeds is not None and self.subseed_strength != 0:
                subseed = 0 if i >= len(self.subseeds) else self.subseeds[i]
                subnoise = self._randn(noise_shape, self._generator(subseed))

            if noise_shape != self.shape:
                noise = self._randn(noise_shape, self._generator(seed))
            else:
                noise = self._randn(self.shape, generator)

            if subnoise is not None:
                noise = slerp(self.subseed_strength, noise, subnoise)

            if noise_shape != self.shape:
                x = self._randn(self.shape, generator)
                dx = (self.shape[2] - noise_shape[2]) // 2
                dy = (self.shape[1] - noise_shape[1]) // 2
                w = noise_shape[2] if dx >= 0 else noise_shape[2] + 2 * dx
                h = noise_shape[1] if dy >= 0 else noise_shape[1] + 2 * dy
                tx = 0 if dx < 0 else dx
                ty = 0 if dy < 0 else dy
                dx = max(-dx, 0)
                dy = max(-dy, 0)

                x[:, ty:ty + h, tx:tx + w] = noise[:, dy:dy + h, dx:dx + w]
                noise = x

            xs.append(noise)

        delta = self.settings.eta_noise_seed_delta or 0
        if delta:
            self.generators = [self._generator(seed + delta) for seed in self.seeds]

        return torch.stack(xs)

    def next(self):
        if self.is_first:
            self.is_first = False
            return self.first()
        return torch.stack([self._randn(self.shape, g) for g in self.generators])
