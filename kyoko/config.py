"""Explicit settings. Replaces A1111's global `shared.opts`.

Field names and defaults match A1111 `modules/shared_options.py`, except `randn_source`. Changing a default changes images.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL.Image import Image


@dataclass(frozen=True)
class EngineSettings:
    # prompt
    emphasis: str = "Original"  # None | Ignore | Original | No norm
    comma_padding_backtrack: int = 20
    use_old_scheduling: bool = False
    wildcards_same_seed: bool = False  # all images of a request get the same lines
    wildcards_write_infotext: bool = True  # also keep the prompt before the replacement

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

    # img2img and Hires fix
    img2img_extra_noise: float = 0.0
    img2img_fix_steps: bool = False  # do exactly `steps`. Hires fix always does
    initial_noise_multiplier: float = 1.0
    img2img_background_color: str = "#ffffff"  # behind transparent images
    overlay_inpaint: bool = True  # put the original over the parts that are not masked

    # upscalers
    upscaler_for_img2img: str | None = None
    ESRGAN_tile: int = 192  # 0 = no tiles
    ESRGAN_tile_overlap: int = 8


@dataclass(frozen=True)
class HiresConfig:
    """The second pass of Hires fix. None and "" mean: as in the first pass."""

    denoising_strength: float = 0.75
    scale: float = 2.0
    resize_x: int = 0  # with resize_y instead of scale. 0: from the other one
    resize_y: int = 0
    upscaler: str | None = None  # a key of upscale.LATENT_MODES or the name of an upscaler. None: "Latent"
    steps: int = 0  # 0: as in the first pass
    sampler_name: str | None = None
    scheduler: str | None = None
    prompt: str = ""
    negative_prompt: str = ""


@dataclass(frozen=True)
class Img2ImgConfig:
    """Images to start from. With a mask only the white part of it changes."""

    images: tuple[Image, ...]  # one for the whole batch, or one for each image of the batch
    denoising_strength: float = 0.75
    resize_mode: int = 0  # 0 just resize, 1 crop and resize, 2 resize and fill, 3 just resize (latent)
    mask: Image | None = None
    mask_blur_x: int = 4
    mask_blur_y: int = 4
    mask_round: bool = True  # False: soft edges in the latent too
    inpainting_fill: int = 0  # start from: 0 colors around the mask, 1 the original, 2 latent noise, 3 latent nothing
    inpaint_full_res: bool = True  # generate only the area around the mask, at the full size
    inpaint_full_res_padding: int = 0
    inpainting_mask_invert: bool = False


@dataclass(frozen=True)
class ThresholdConfig:
    """Dynamic thresholding. The choices are in engine/dynthres.py."""

    mimic_scale: float = 7.0
    threshold_percentile: float = 100.0
    mimic_mode: str = "Constant"
    mimic_scale_min: float = 0.0
    cfg_mode: str = "Constant"
    cfg_scale_min: float = 0.0
    sched_val: float = 4.0
    separate_feature_channels: bool = True
    scaling_startpoint: str = "MEAN"  # MEAN | ZERO
    variability_measure: str = "AD"  # AD | STD
    interpolate_phi: float = 1.0


@dataclass(frozen=True)
class UltimateConfig:
    """Ultimate SD upscale. Uses the first image and the denoising strength of the img2img request."""

    tile_width: int = 512  # 0: as the height
    tile_height: int = 0  # 0: as the width
    mask_blur: int = 8
    padding: int = 32
    seams_fix_width: int = 64
    seams_fix_denoise: float = 0.35
    seams_fix_padding: int = 16
    upscaler: str = "None"
    redraw_mode: int = 0  # 0 linear, 1 chess, 2 none
    seams_fix_mask_blur: int = 4
    seams_fix_type: int = 0  # 0 none, 1 band pass, 2 half tile offset pass, 3 the same with intersections
    target_size_type: int = 0  # 0 width and height of the request, 1 custom size, 2 scale from the image size
    custom_width: int = 2048
    custom_height: int = 2048
    custom_scale: float = 2.0


@dataclass(frozen=True)
class GenerationConfig:
    """One request: txt2img, or img2img if `img2img` is set. Sampler and scheduler use A1111 display names."""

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
    hires: HiresConfig | None = None
    img2img: Img2ImgConfig | None = None
    dynamic_thresholding: ThresholdConfig | None = None
    ultimate: UltimateConfig | None = None  # needs img2img
