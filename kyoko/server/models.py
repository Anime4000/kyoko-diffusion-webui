"""Requests and answers of the API.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/api/models.py (AGPL-3.0). A1111 builds the txt2img
request from the fields of its processing classes. Here they are written out; a test compares both.
"""

from __future__ import annotations

from typing import Annotated, Any, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _whole(value):
    """A1111 (pydantic 1) cuts 7.5 to 7 where a whole number is expected."""
    return int(value) if isinstance(value, float) and value == value and abs(value) != float("inf") else value


Int = Annotated[int, BeforeValidator(_whole)]


class Txt2ImgRequest(BaseModel):
    model_config = ConfigDict(coerce_numbers_to_str=True, protected_namespaces=())

    prompt: Optional[str] = ""
    negative_prompt: Optional[str] = ""
    styles: Optional[list[str]] = None
    seed: Optional[Int] = -1
    subseed: Optional[Int] = -1
    subseed_strength: Optional[float] = 0
    seed_resize_from_h: Optional[Int] = -1
    seed_resize_from_w: Optional[Int] = -1
    sampler_name: Optional[str] = None
    scheduler: Optional[str] = None
    batch_size: Optional[Int] = 1
    n_iter: Optional[Int] = 1
    steps: Optional[Int] = 50
    cfg_scale: Optional[float] = 7.0
    width: Optional[Int] = 512
    height: Optional[Int] = 512
    restore_faces: Optional[bool] = None
    tiling: Optional[bool] = None
    do_not_save_samples: Optional[bool] = False
    do_not_save_grid: Optional[bool] = False
    eta: Optional[float] = None
    denoising_strength: Optional[float] = None
    s_min_uncond: Optional[float] = None
    s_churn: Optional[float] = None
    s_tmax: Optional[float] = None
    s_tmin: Optional[float] = None
    s_noise: Optional[float] = None
    override_settings: Optional[dict[str, Any]] = None
    override_settings_restore_afterwards: Optional[bool] = True
    refiner_checkpoint: Optional[str] = None
    refiner_switch_at: Optional[float] = None
    disable_extra_networks: Optional[bool] = False
    firstpass_image: Optional[str] = None
    comments: Optional[dict] = None
    enable_hr: Optional[bool] = False
    firstphase_width: Optional[Int] = 0
    firstphase_height: Optional[Int] = 0
    hr_scale: Optional[float] = 2.0
    hr_upscaler: Optional[str] = None
    hr_second_pass_steps: Optional[Int] = 0
    hr_resize_x: Optional[Int] = 0
    hr_resize_y: Optional[Int] = 0
    hr_checkpoint_name: Optional[str] = None
    hr_sampler_name: Optional[str] = None
    hr_scheduler: Optional[str] = None
    hr_prompt: Optional[str] = ""
    hr_negative_prompt: Optional[str] = ""
    force_task_id: Optional[str] = None
    sampler_index: Optional[str] = "Euler"
    script_name: Optional[str] = None
    script_args: Optional[list] = []
    send_images: Optional[bool] = True
    save_images: Optional[bool] = False
    alwayson_scripts: Optional[dict] = {}
    infotext: Optional[str] = None


class Txt2ImgResponse(BaseModel):
    images: list[str] = Field(description="base64")
    parameters: dict
    info: str = Field(description="JSON")


class PNGInfoRequest(BaseModel):
    image: str = Field(description="base64")


class PNGInfoResponse(BaseModel):
    info: str
    items: dict
    parameters: dict


class ProgressResponse(BaseModel):
    progress: float
    eta_relative: float
    state: dict
    current_image: Optional[str] = None
    textinfo: Optional[str] = None


class SamplerItem(BaseModel):
    name: str
    aliases: list[str]
    options: dict[str, str]


class SchedulerItem(BaseModel):
    name: str
    label: str
    aliases: Optional[list[str]]
    default_rho: Optional[float]
    need_inner_model: Optional[bool]


class UpscalerItem(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    name: str
    model_name: Optional[str]
    model_path: Optional[str]
    model_url: Optional[str]
    scale: Optional[float]


class LatentUpscalerModeItem(BaseModel):
    name: str


class SDModelItem(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    title: str
    model_name: str
    hash: Optional[str]
    sha256: Optional[str]
    filename: str
    config: Optional[str]
