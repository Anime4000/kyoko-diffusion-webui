"""The two A1111 extensions that are built in, with the script arguments they have in A1111.

Argument order from mcmonkeyprojects/sd-dynamic-thresholding scripts/dynamic_thresholding.py (MIT)
and Coyote-A/ultimate-upscale-for-automatic1111 scripts/ultimate-upscale.py (GPL-3.0).
"""

from __future__ import annotations

from dataclasses import fields

from kyoko.config import ThresholdConfig, UltimateConfig

THRESHOLD, ULTIMATE = "Dynamic Thresholding (CFG Scale Fix)", "Ultimate SD upscale"
THRESHOLD_ARGS = ("enabled", "mimic_scale", "threshold_percentile", "mimic_mode", "mimic_scale_min", "cfg_mode", "cfg_scale_min", "sched_val",
                  "separate_feature_channels", "scaling_startpoint", "variability_measure", "interpolate_phi")
ULTIMATE_ARGS = ("info", "tile_width", "tile_height", "mask_blur", "padding", "seams_fix_width", "seams_fix_denoise", "seams_fix_padding",
                 "upscaler", "save_upscaled_image", "redraw_mode", "save_seams_fix_image", "seams_fix_mask_blur", "seams_fix_type",
                 "target_size_type", "custom_width", "custom_height", "custom_scale")
THRESHOLD_FROM_INFOTEXT = {
    "mimic_scale": "Mimic scale", "separate_feature_channels": "Separate Feature Channels", "scaling_startpoint": "Scaling Startpoint",
    "variability_measure": "Variability Measure", "interpolate_phi": "Interpolate Phi", "threshold_percentile": "Threshold percentile",
    "mimic_scale_min": "Mimic scale minimum", "mimic_mode": "Mimic mode", "cfg_mode": "CFG mode", "cfg_scale_min": "CFG scale minimum",
    "sched_val": "Scheduler value",
}


class ScriptError(ValueError):
    pass


def _build(cls, script: str, values: dict):
    """null means the default. 7 stays 7 and does not become 7.0, because it is written to the PNG text."""
    result = {}
    for field in fields(cls):
        value, kind = values.get(field.name), type(field.default)
        if value is None:
            continue
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if kind is bool:
            value = bool(value)
        elif kind is int and is_number and value == value and abs(value) != float("inf"):
            value = int(value)
        elif not (kind is float and is_number or kind is str and isinstance(value, str)):
            raise ScriptError(f"{script}: {field.name} cannot be {value!r}")
        result[field.name] = value
    return cls(**result)


def threshold_from_infotext(values: dict) -> dict:
    """The arguments that are in the PNG text. Empty: it was off."""
    if "Dynamic thresholding enabled" not in values:
        return {}
    kinds, found = {f.name: type(f.default) for f in fields(ThresholdConfig)}, {"enabled": True}
    for name, label in THRESHOLD_FROM_INFOTEXT.items():
        if (value := values.get(label)) is not None:
            try:
                found[name] = str(value) == "True" if kinds[name] is bool else kinds[name](value)
            except ValueError:
                pass  # keeps the default
    return found


def read_threshold(scripts: dict | None, infotext: dict) -> ThresholdConfig | None:
    """scripts: alwayson_scripts of the request. As in A1111, missing arguments are the defaults and extra ones are ignored."""
    values = threshold_from_infotext(infotext)
    for name, content in (scripts or {}).items():
        if name.lower() == THRESHOLD.lower():
            values.update(zip(THRESHOLD_ARGS, (content or {}).get("args") or ()))
    return _build(ThresholdConfig, THRESHOLD, values) if values.get("enabled") else None


def read_ultimate(args: list | None, upscalers: list[str]) -> tuple[UltimateConfig, bool, bool]:
    """(config, save the upscaled image, save the image after the seams fix). upscaler: position in the list, as in A1111, or name."""
    if len(args or ()) != len(ULTIMATE_ARGS):
        raise ScriptError(f"{ULTIMATE}: expected {len(ULTIMATE_ARGS)} script_args: {', '.join(ULTIMATE_ARGS)}")
    values = dict(zip(ULTIMATE_ARGS, args))
    index = values["upscaler"]
    if isinstance(index, int):
        if index not in range(len(upscalers)):
            raise ScriptError(f"{ULTIMATE}: there is no upscaler number {index}")
        values["upscaler"] = upscalers[index]
    return _build(UltimateConfig, ULTIMATE, values), bool(values["save_upscaled_image"]), bool(values["save_seams_fix_image"])
