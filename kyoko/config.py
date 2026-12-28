"""Explicit settings. Replaces A1111's global `shared.opts`.

Field names and defaults match A1111 `modules/shared_options.py`, except `randn_source`. Changing a default changes images.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineSettings:
    # prompt
    emphasis: str = "Original"  # None | Ignore | Original | No norm
    comma_padding_backtrack: int = 20
    use_old_scheduling: bool = False

    # text encoder
    CLIP_stop_at_last_layers: int = 1
    sdxl_clip_l_skip: bool = False  # SDXL ignores clip skip unless this is on
    sdxl_crop_top: int = 0
    sdxl_crop_left: int = 0

    # noise
    randn_source: str = "CPU"  # GPU | CPU | NV. A1111: GPU. CPU gives the same noise on every computer.
    eta_noise_seed_delta: int = 0

    # sampling
    enable_quantization: bool = False
    eta_ancestral: float = 1.0
    s_churn: float = 0.0
    s_tmin: float = 0.0
    s_tmax: float = 0.0  # 0 = inf
    s_noise: float = 1.0
    s_min_uncond: float = 0.0
    s_min_uncond_all: bool = False
    skip_early_cond: float = 0.0
    sgm_noise_multiplier: bool = False
    batch_cond_uncond: bool = True
    pad_cond_uncond: bool = False
    pad_cond_uncond_v0: bool = False

    # schedule
    sigma_min: float = 0.0  # 0 = model default
    sigma_max: float = 0.0
    rho: float = 0.0
    always_discard_next_to_last_sigma: bool = False
    use_old_karras_scheduler_sigmas: bool = False
    beta_dist_alpha: float = 0.6
    beta_dist_beta: float = 0.6
    sd_noise_schedule: str = "Default"  # Default | Zero Terminal SNR
    use_downcasted_alpha_bar: bool = False


@dataclass(frozen=True)
class GenerationConfig:
    """One txt2img request. Sampler and scheduler use A1111 display names."""

    prompt: str = ""
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    steps: int = 20
    cfg_scale: float = 7.0
    sampler_name: str = "DPM++ 2M"
    scheduler: str = "Automatic"
    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0.0
    seed_resize_from_w: int = 0
    seed_resize_from_h: int = 0
    batch_size: int = 1
    n_iter: int = 1
