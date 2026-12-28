"""Scaled dot product attention, shared by the UNet and the VAE.

Same backends as A1111 with --opt-sdp-no-mem-attention: everything except memory efficient.
Ported from AUTOMATIC1111/stable-diffusion-webui modules/sd_hijack_optimizations.py (AGPL-3.0).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BACKENDS = [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION]


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    with sdpa_kernel(BACKENDS):
        return F.scaled_dot_product_attention(q, k, v)
