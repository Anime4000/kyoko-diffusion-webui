"""Noise for the DPM++ SDE samplers: a Brownian path that depends only on the seed.

Ported from:
- google-research/torchsde _brownian/brownian_interval.py, derived.py (Apache-2.0): the halfway tree
  without Levy area, as used by BrownianTree
- crowsonkb/k-diffusion sampling.py (MIT): BatchedBrownianTree, BrownianTreeNoiseSampler
- AUTOMATIC1111/stable-diffusion-webui modules/sd_samplers_common.py (AGPL-3.0): the noise of every
  node follows randn_source
"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np
import torch

from kyoko.config import EngineSettings
from kyoko.engine import rng

POOL_SIZE = 24
DIGITS = 6  # times are rounded to 1e-6
CACHE_SIZE = 45


class BrownianTree:
    """A node is (depth, key, start, end). Halves have the keys 2 * key and 2 * key + 1."""

    def __init__(self, shape, seed: int, t0: float, t1: float, settings: EngineSettings, device, dtype):
        self.shape = tuple(shape)
        self.seed = seed
        self.settings = settings
        self.device = torch.device(device)
        self.dtype = dtype
        self.root = (0, 0, round(t0, DIGITS), round(t1, DIGITS))
        self.cache: OrderedDict = OrderedDict()

        first_seed = np.random.SeedSequence(entropy=seed, pool_size=POOL_SIZE).generate_state(3)[0]
        self.root_value = self._randn(first_seed) * math.sqrt(t1 - t0)

    def _randn(self, seed):
        generator = rng.create_generator(int(seed), self.settings, self.device)
        return rng.randn(self.shape, generator, self.device).to(self.dtype)

    @staticmethod
    def _children(node):
        depth, key, start, end = node
        middle = round(0.5 * (end + start), DIGITS)
        return (depth + 1, 2 * key, start, middle), (depth + 1, 2 * key + 1, middle, end)

    def _pieces(self, node, ta, tb):
        """The nodes that make up [ta, tb], in order."""
        _, _, start, end = node
        if ta == start and tb == end:
            return [node]
        left, right = self._children(node)
        middle = left[3]
        if tb <= middle:
            return self._pieces(left, ta, tb)
        if ta >= middle:
            return self._pieces(right, ta, tb)
        return self._pieces(left, ta, middle) + self._pieces(right, middle, tb)

    def _value(self, node, parents):
        """Increment over one node. parents: the path from the root."""
        if not parents:
            return self.root_value
        if node in self.cache:
            self.cache.move_to_end(node)
            return self.cache[node]

        parent = parents[-1]
        whole = self._value(parent, parents[:-1])
        depth, key, start, end = parent
        middle = self._children(parent)[0][3]

        seeds = np.random.SeedSequence(entropy=self.seed, spawn_key=(key, depth), pool_size=POOL_SIZE)
        noise = self._randn(seeds.generate_state(4)[0])
        h_reciprocal = 1 / (end - start)
        left_diff, right_diff = middle - start, end - middle
        mean = left_diff * whole * h_reciprocal
        var = left_diff * right_diff * h_reciprocal
        left = mean + math.sqrt(var) * noise

        value = left if node[1] % 2 == 0 else whole - left
        self.cache[node] = value
        if len(self.cache) > CACHE_SIZE:
            self.cache.popitem(last=False)
        return value

    def _path(self, node):
        path, current = [], self.root
        while current != node:
            path.append(current)
            # the next bit of the key says left or right
            bit = (node[1] >> (node[0] - current[0] - 1)) & 1
            current = self._children(current)[bit]
        return path

    def __call__(self, ta: float, tb: float) -> torch.Tensor:
        _, _, start, end = self.root
        ta, tb = (min(max(t, start), end) for t in (ta, tb))
        if ta == tb:
            return torch.zeros(self.shape, dtype=self.dtype, device=self.device)

        total = None
        for node in self._pieces(self.root, round(ta, DIGITS), round(tb, DIGITS)):
            value = self._value(node, self._path(node))
            total = value if total is None else total + value
        return total


class BrownianNoise:
    """noise(sigma, sigma_next) for a batch, one tree per seed."""

    def __init__(self, x, sigmas, seeds, settings: EngineSettings):
        t0, t1 = float(sigmas[sigmas > 0].min()), float(sigmas.max())
        self.trees = [BrownianTree(x.shape[1:], seed, t0, t1, settings, x.device, x.dtype) for seed in seeds]

    def __call__(self, sigma, sigma_next):
        t0, t1 = torch.as_tensor(sigma), torch.as_tensor(sigma_next)
        low, high, sign = (t0, t1, 1) if t0 < t1 else (t1, t0, -1)
        w = torch.stack([tree(float(low), float(high)) for tree in self.trees]) * sign
        return w / (t1 - t0).abs().sqrt()
