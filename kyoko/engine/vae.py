"""SDXL VAE. Module names equal the checkpoint keys under `first_stage_model.`.

Ported from:
- Stability-AI/generative-models sgm/modules/diffusionmodules/model.py, sgm/models/autoencoder.py,
  sgm/modules/distributions/distributions.py (MIT)
- AUTOMATIC1111/stable-diffusion-webui modules/sd_hijack.py, sd_hijack_optimizations.py (AGPL-3.0):
  torch silu as the nonlinearity, SDP attention.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from kyoko.engine.attention import attention

SCALE_FACTOR = 0.13025


@dataclass(frozen=True)
class VAEConfig:
    ch: int = 128
    ch_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    in_channels: int = 3
    z_channels: int = 4


def _norm(channels):
    return nn.GroupNorm(32, channels, eps=1e-6)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))  # asymmetric padding


class ResnetBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm1 = _norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = _norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        if in_channels != out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if hasattr(self, "nin_shortcut"):
            x = self.nin_shortcut(x)
        return x + h


class AttnBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = _norm(channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        h = self.norm(x)
        q, k, v = (layer(h).flatten(2).transpose(1, 2).contiguous() for layer in (self.q, self.k, self.v))
        out = attention(q, k, v).transpose(1, 2).reshape(x.shape)
        return x + self.proj_out(out)


class Mid(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block_1 = ResnetBlock(channels, channels)
        self.attn_1 = AttnBlock(channels)
        self.block_2 = ResnetBlock(channels, channels)

    def forward(self, x):
        return self.block_2(self.attn_1(self.block_1(x)))


class Level(nn.Module):
    """One resolution. The resample layer is `downsample` or `upsample`, as in the checkpoint."""

    def __init__(self, channels_in, channels_out, blocks, **resample):
        super().__init__()
        self.block = nn.ModuleList(
            [ResnetBlock(channels_in if i == 0 else channels_out, channels_out) for i in range(blocks)]
        )
        self.resample_name = next(iter(resample), None)
        for name, layer in resample.items():
            self.add_module(name, layer)

    def forward(self, x):
        for block in self.block:
            x = block(x)
        return getattr(self, self.resample_name)(x) if self.resample_name else x


class Encoder(nn.Module):
    def __init__(self, c: VAEConfig):
        super().__init__()
        self.conv_in = nn.Conv2d(c.in_channels, c.ch, 3, padding=1)
        self.down = nn.ModuleList()
        channels = c.ch
        for i, mult in enumerate(c.ch_mult):
            out = c.ch * mult
            resample = {"downsample": Downsample(out)} if i != len(c.ch_mult) - 1 else {}
            self.down.append(Level(channels, out, c.num_res_blocks, **resample))
            channels = out
        self.mid = Mid(channels)
        self.norm_out = _norm(channels)
        self.conv_out = nn.Conv2d(channels, 2 * c.z_channels, 3, padding=1)

    def forward(self, x):
        h = self.conv_in(x)
        for level in self.down:
            h = level(h)
        return self.conv_out(F.silu(self.norm_out(self.mid(h))))


class Decoder(nn.Module):
    def __init__(self, c: VAEConfig):
        super().__init__()
        channels = c.ch * c.ch_mult[-1]
        self.conv_in = nn.Conv2d(c.z_channels, channels, 3, padding=1)
        self.mid = Mid(channels)
        levels = []
        for i, mult in reversed(list(enumerate(c.ch_mult))):
            out = c.ch * mult
            resample = {"upsample": Upsample(out)} if i != 0 else {}
            levels.insert(0, Level(channels, out, c.num_res_blocks + 1, **resample))
            channels = out
        self.up = nn.ModuleList(levels)  # low index is high resolution
        self.norm_out = _norm(channels)
        self.conv_out = nn.Conv2d(channels, c.in_channels, 3, padding=1)

    def forward(self, z):
        h = self.mid(self.conv_in(z))
        for level in reversed(self.up):
            h = level(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class VAE(nn.Module):
    """Works on unscaled latents. The caller applies SCALE_FACTOR."""

    def __init__(self, config: VAEConfig = VAEConfig()):
        super().__init__()
        self.config = config
        z = config.z_channels
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.quant_conv = nn.Conv2d(2 * z, 2 * z, 1)
        self.post_quant_conv = nn.Conv2d(z, z, 1)

    def latent_size(self, pixels: int) -> int:
        """Of the encoder. Decoding needs a multiple of 8, encoding does not."""
        for _ in self.config.ch_mult[1:]:
            pixels = (pixels - 2) // 2 + 1  # Downsample: one pixel of padding at the end, then a 3x3 layer with stride 2
        return pixels

    def encode(self, x, noise):
        """x: image in -1..1. noise: standard normal, same shape as the latent."""
        mean, logvar = self.quant_conv(self.encoder(x)).chunk(2, dim=1)
        std = torch.exp(0.5 * logvar.clamp(-30.0, 20.0))
        return mean + std * noise

    def decode(self, z):
        return self.decoder(self.post_quant_conv(z))
