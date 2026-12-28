"""The options clients read and change with /sdapi/v1/options. Names and defaults are those of A1111.

Based on AUTOMATIC1111/stable-diffusion-webui modules/options.py, shared_options.py (AGPL-3.0).
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from kyoko.config import EngineSettings

ENGINE = {f.name: f.default for f in fields(EngineSettings)}
OTHER = {
    "sd_model_checkpoint": None,
    "samples_save": True,
    "samples_format": "png",
    "jpeg_quality": 80,
    "webp_lossless": False,
    "return_grid": True,
    "grid_save": True,
    "grid_only_if_multiple": True,
    "grid_prevent_empty_spots": False,
    "n_rows": -1,
    "grid_background_color": "#ffffff",
    "live_previews_enable": True,
    "show_progress_every_n_steps": 10,
}
TAGS = {  # of a1111-sd-webui-tagcomplete
    "tac_active": True,
    "tac_activeIn.negativePrompts": True,
    "tac_maxResults": 5,
    "tac_showAllResults": False,
    "tac_alias.searchByAlias": True,
    "tac_useLoras": True,
    "tac_useEmbeddings": True,
    "tac_useWildcards": True,
    "tac_sortWildcardResults": True,
    "tac_replaceUnderscores": True,
    "tac_undersocreReplacementExclusionList":
        "0_0,(o)_(o),+_+,+_-,._.,<o>_<o>,<|>_<|>,=_=,>_<,3_3,6_9,>_o,@_@,^_^,o_o,u_u,x_x,|_|,||_||",
    "tac_escapeParentheses": True,
    "tac_appendComma": True,
    "tac_appendSpace": True,
    "tac_alwaysSpaceAtEnd": True,
    "tac_frequencySort": True,
    "tac_frequencyMinCount": 3,
    "tac_frequencyMaxAge": 30,
    "tac_frequencyRecommendCap": 10,
}
DEFAULTS = {**OTHER, **TAGS, **ENGINE}

# A1111 options that can change an image. Ignored here, so the user is told.
UNSUPPORTED = {
    "sd_vae": ("Automatic", "None", None), "tiling": (False,), "face_restoration": (False,), "token_merging_ratio": (0,),
    "sd_vae_decode_method": ("Full",), "sd_vae_encode_method": ("Full",), "sd_hypernetwork": ("None",), "fp8_storage": ("Disable",), "sd_unet": ("Automatic", "None"),
    "use_old_hires_fix_width_height": (False,), "hires_fix_use_firstpass_conds": (False,),
    "img2img_color_correction": (False,), "return_mask": (False,), "return_mask_composite": (False,), "save_mask": (False,),
    "save_mask_composite": (False,), "save_init_img": (False,),
    "no_dpmpp_sde_batch_determinism": (False,), "sd_lora": ("None",), "upcast_attn": (False,),
}

# text in a PNG -> option. Read by the `infotext` field of a request.
FROM_INFOTEXT = {
    "Model hash": "sd_model_checkpoint", "Emphasis": "emphasis", "Clip skip": "CLIP_stop_at_last_layers", "RNG": "randn_source",
    "NGMS": "s_min_uncond", "NGMS all steps": "s_min_uncond_all", "Pad conds": "pad_cond_uncond", "Pad conds v0": "pad_cond_uncond_v0",
    "Old prompt editing timelines": "use_old_scheduling", "Downcast alphas_cumprod": "use_downcasted_alpha_bar",
    "Eta": "eta_ancestral", "Sigma churn": "s_churn", "Sigma tmin": "s_tmin", "Sigma tmax": "s_tmax", "Sigma noise": "s_noise",
    "Schedule min sigma": "sigma_min", "Schedule max sigma": "sigma_max", "Schedule rho": "rho", "ENSD": "eta_noise_seed_delta",
    "Discard penultimate sigma": "always_discard_next_to_last_sigma", "SGM noise multiplier": "sgm_noise_multiplier",
    "Noise Schedule": "sd_noise_schedule", "Skip Early CFG": "skip_early_cond",
    "Extra noise": "img2img_extra_noise", "Noise multiplier": "initial_noise_multiplier",
    "Beta scheduler alpha": "beta_dist_alpha", "Beta scheduler beta": "beta_dist_beta",
}


class OptionError(ValueError):
    pass


def cast(name: str, value: Any) -> Any:
    """To the type of the default value. Options that are not known here are kept as they are."""
    default = DEFAULTS.get(name)
    if value is None or default is None:
        return value
    if isinstance(default, bool):
        return value not in ("False", "false") and bool(value)
    try:
        return type(default)(value)
    except (TypeError, ValueError):
        raise OptionError(f"option {name}: {value!r} is not a {type(default).__name__}") from None


class Options:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.data = dict(DEFAULTS)
        if self.path and self.path.exists():
            self.update(json.loads(self.path.read_text(encoding="utf-8")))

    def __getitem__(self, name):
        return self.data[name]

    def update(self, values: dict):
        values = {name: cast(name, value) for name, value in values.items()}  # all or nothing
        self.data.update({name: value for name, value in values.items() if value is not None or DEFAULTS.get(name) is None})

    def save(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=4, ensure_ascii=False), encoding="utf-8")

    def copy(self) -> Options:
        result = Options()
        result.data = dict(self.data)
        return result

    def engine_settings(self, **changes) -> EngineSettings:
        return EngineSettings(**{**{name: self.data[name] for name in ENGINE}, **changes})

    def unsupported(self) -> list[str]:
        return [f"option {name} is not supported" for name, allowed in UNSUPPORTED.items()
                if name in self.data and self.data[name] not in allowed]
